import asyncio
import base64
import copy
import functools
import io
import unittest
from types import SimpleNamespace

import msgspec
import numpy as np
import torch
from PIL import Image

from sglang.srt.hf_transformers import get_config, get_processor
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.multimodal_processor import (
    get_mm_processor,
    import_processors,
)
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.multimodal.token_space_mm_process.models.minimax_m3 import (
    MiniMaxM3TokenSpaceProcessStrategy,
    MiniMaxM3TokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
    serving_spec_for,
    strategy_for,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_PROCESSOR_FILES = [
    "config.json",
    "configuration_minimax_m3_vl.py",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
]
_CACHE_IDENTITY_ITEM_FIELDS = (
    "hash",
    "pad_value",
    "pad_values",
    "identity",
    "processor_fingerprint",
)


@functools.cache
def _checkpoint(repo, revision):
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            repo, revision=revision, allow_patterns=_PROCESSOR_FILES
        )
    except Exception as error:
        raise unittest.SkipTest(f"{repo} processor files unavailable: {error}")


def _encode_image(image, image_format, **save_kwargs):
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, **save_kwargs)
    mime = "jpeg" if image_format == "JPEG" else image_format.lower()
    return f"data:image/{mime};base64," + base64.b64encode(buffer.getvalue()).decode()


def _noise(width, height, seed, channels=3):
    rng = np.random.default_rng(seed)
    shape = (height, width) if channels == 1 else (height, width, channels)
    return rng.integers(0, 256, shape, dtype=np.uint8)


def _png(width, height, seed=0):
    return _encode_image(Image.fromarray(_noise(width, height, seed)), "PNG")


def _exif_jpeg(width, height, orientation, seed=0):
    exif = Image.Exif()
    exif[0x0112] = orientation
    return _encode_image(
        Image.fromarray(_noise(width, height, seed)), "JPEG", exif=exif, quality=92
    )


def _rgba_png(width, height, seed=0):
    rgba = _noise(width, height, seed, channels=4)
    rgba[: height // 4, :, 3] = 0
    return _encode_image(Image.fromarray(rgba), "PNG")


def _palette_png(width, height, seed=0):
    image = Image.fromarray(_noise(width, height, seed)).convert(
        "P", palette=Image.Palette.ADAPTIVE, colors=32
    )
    return _encode_image(image, "PNG", transparency=3)


def _grey_png(width, height, seed=0):
    return _encode_image(Image.fromarray(_noise(width, height, seed, 1)), "PNG")


def _la_png(width, height, seed=0):
    la = np.stack([_noise(width, height, seed, 1), _noise(width, height, seed + 1, 1)])
    return _encode_image(Image.fromarray(np.moveaxis(la, 0, -1), mode="LA"), "PNG")


def _cmyk_jpeg(width, height, seed=0):
    image = Image.fromarray(_noise(width, height, seed)).convert("CMYK")
    return _encode_image(image, "JPEG", quality=90)


_IMAGES = {
    "portrait_710x1010": lambda: _png(710, 1010, 1),
    "screen_1920x1080": lambda: _png(1920, 1080, 2),
    "phone_1080x1920": lambda: _png(1080, 1920, 3),
    "square_224": lambda: _png(224, 224, 4),
    "odd_333x217": lambda: _png(333, 217, 5),
    "tiny_20x30": lambda: _png(20, 30, 6),
    "tiny_1x1": lambda: _png(1, 1, 7),
    "thin_50x400": lambda: _png(50, 400, 8),
    "strip_3000x20": lambda: _png(3000, 20, 9),
    "huge_4000x3000": lambda: _png(4000, 3000, 10),
    "huge_5000x5000": lambda: _png(5000, 5000, 11),
    "exif_rotated_jpeg": lambda: _exif_jpeg(640, 360, 6, 12),
    "exif_mirrored_jpeg": lambda: _exif_jpeg(500, 300, 5, 13),
    "rgba_png": lambda: _rgba_png(800, 600, 14),
    "palette_png": lambda: _palette_png(300, 200, 15),
    "grey_png": lambda: _grey_png(256, 512, 16),
    "la_png": lambda: _la_png(400, 300, 17),
    "cmyk_jpeg": lambda: _cmyk_jpeg(640, 480, 18),
}


def _image_part():
    return {"type": "image"}


def _text_part(text):
    return {"type": "text", "text": text}


class _MiniMaxM3TokenSpaceCase(CustomTestCase):
    repo = None
    revision = None

    @classmethod
    def setUpClass(cls):
        checkpoint = _checkpoint(cls.repo, cls.revision)
        cls.hf_config = get_config(checkpoint, trust_remote_code=True)
        cls.processor = get_processor(checkpoint, trust_remote_code=True)
        cls.tokenizer = cls.processor.tokenizer
        cls.images = {name: make() for name, make in _IMAGES.items()}

    def _publish(self, mm_process_config, worker_num=1):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config=mm_process_config,
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=worker_num,
            enable_token_space_processor=True,
        )
        server_args._model_config = SimpleNamespace(dtype=torch.bfloat16)
        publish(server_args, role="test")
        return server_args

    def _routes(self, mm_process_config=None, worker_num=1):
        server_args = self._publish(copy.deepcopy(mm_process_config or {}), worker_num)
        import_processors("sglang.srt.multimodal.processors")
        register_token_space_models()
        native = get_mm_processor(
            self.hf_config,
            server_args,
            self.processor,
            None,
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        )
        self.addCleanup(native.shutdown)
        legacy = MiniMaxM3VLProcessor(self.hf_config, server_args, self.processor, None)
        self.addCleanup(legacy.shutdown)
        legacy.bind_model_dtype(torch.bfloat16)
        return legacy, native

    def _chat(self, turns):
        messages = []
        for index, turn in enumerate(turns):
            if index:
                messages.append({"role": "assistant", "content": f"Answer {index}."})
            messages.append({"role": "user", "content": turn})
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return text, self.tokenizer.encode(text, add_special_tokens=False)

    def _run_all(self, legacy, native, text, input_ids, image_data):
        obj = GenerateReqInput(text=text, image_data=image_data)
        return {
            "legacy_text": asyncio.run(
                legacy.process_mm_data_async(
                    image_data=image_data,
                    audio_data=None,
                    input_text=text,
                    request_obj=obj,
                )
            ),
            "legacy_ids": asyncio.run(
                legacy.process_mm_data_async(
                    image_data=image_data,
                    audio_data=None,
                    input_text=list(input_ids),
                    request_obj=obj,
                )
            ),
            "native": asyncio.run(
                native.process_mm_data_async(
                    image_data=image_data,
                    audio_data=None,
                    input_text=list(input_ids),
                    request_obj=obj,
                )
            ),
        }

    def _assert_native_matches_legacy(self, legacy, native, turns, image_data):
        text, input_ids = self._chat(turns)
        outputs = self._run_all(legacy, native, text, input_ids, image_data)
        self.assertEqual(len(outputs["native"].mm_items), len(image_data))
        self.assert_same_output(outputs["native"], outputs["legacy_text"])
        self.assert_same_output(outputs["native"], outputs["legacy_ids"])
        return outputs["native"]

    def test_registry_and_factory_select_the_minimax_strategy(self):
        register_token_space_models()
        self.assertIs(strategy_for(self.hf_config), MiniMaxM3TokenSpaceProcessStrategy)
        self.assertIs(serving_spec_for(self.hf_config), MiniMaxM3TokenSpaceServingSpec)
        legacy, native = self._routes()
        self.assertIsInstance(native, TokenSpaceSGLangProcessor)
        self.assertEqual(native.mm_tokens.image_token, legacy.mm_tokens.image_token)
        self.assertEqual(
            native.mm_tokens.image_token_id, legacy.mm_tokens.image_token_id
        )
        self.assertIsNone(native.mm_tokens.video_token)
        strategy = native._core.strategy
        self.assertFalse(strategy.gpu_image_decode)
        self.assertTrue(strategy.apply_exif_orientation)
        self.assertEqual(strategy.rgb_conversion, "convert")
        self.assertEqual(
            strategy.resolve_media_options(
                self.processor, image_device="cuda:0", video_device="cuda:0"
            )[Modality.IMAGE],
            {},
        )

    def test_each_image_alone_matches_legacy(self):
        legacy, native = self._routes()
        for name, url in self.images.items():
            for source in (ImageData(url=url), url):
                with self.subTest(image=name, source=type(source).__name__):
                    self._assert_native_matches_legacy(
                        legacy,
                        native,
                        [[_text_part("Look."), _image_part(), _text_part("Describe.")]],
                        [source],
                    )

    def test_max_long_side_pixel_matches_legacy(self):
        legacy, native = self._routes()
        for name in ("portrait_710x1010", "huge_4000x3000", "tiny_20x30", "rgba_png"):
            for limit in (112, 252, 1008, 2016, 3584):
                with self.subTest(image=name, max_long_side_pixel=limit):
                    self._assert_native_matches_legacy(
                        legacy,
                        native,
                        [[_image_part(), _text_part("Describe.")]],
                        [ImageData(url=self.images[name], max_long_side_pixel=limit)],
                    )

    def test_server_max_pixels_matches_legacy(self):
        legacy, native = self._routes({"image": {"max_pixels": 200704}})
        image_data = [
            ImageData(url=self.images["screen_1920x1080"]),
            ImageData(url=self.images["portrait_710x1010"], max_long_side_pixel=252),
            ImageData(url=self.images["tiny_20x30"]),
            ImageData(url=self.images["exif_rotated_jpeg"]),
        ]
        self._assert_native_matches_legacy(
            legacy,
            native,
            [[_image_part() for _ in image_data] + [_text_part("Compare.")]],
            image_data,
        )

    def test_several_images_and_turns_match_legacy(self):
        legacy, native = self._routes()
        names = list(self.images)
        image_data = [ImageData(url=self.images[name]) for name in names[:5]]
        image_data[1] = ImageData(url=self.images[names[1]], max_long_side_pixel=448)
        self._assert_native_matches_legacy(
            legacy,
            native,
            [[_image_part(), _image_part(), _image_part(), _text_part("Compare.")]],
            image_data[:3],
        )
        self._assert_native_matches_legacy(
            legacy,
            native,
            [
                [_text_part("First:"), _image_part()],
                [_image_part(), _text_part("and"), _image_part()],
                [_text_part("Last one."), _image_part(), _image_part()],
            ],
            image_data,
        )

    def test_worker_threads_match_legacy(self):
        legacy, native = self._routes(worker_num=3)
        image_data = [
            ImageData(url=self.images[name])
            for name in ("screen_1920x1080", "palette_png", "exif_rotated_jpeg")
        ]
        self._assert_native_matches_legacy(
            legacy,
            native,
            [[_image_part(), _image_part(), _image_part(), _text_part("Compare.")]],
            image_data,
        )

    def test_identity_separates_different_images(self):
        _, native = self._routes()
        text, input_ids = self._chat(
            [[_image_part(), _image_part(), _image_part(), _image_part()]]
        )
        image_data = [
            ImageData(url=self.images["square_224"]),
            ImageData(url=self.images["odd_333x217"]),
            ImageData(url=self.images["square_224"]),
            ImageData(url=self.images["square_224"], max_long_side_pixel=112),
        ]
        output = asyncio.run(
            native.process_mm_data_async(
                image_data=image_data,
                input_text=input_ids,
                request_obj=GenerateReqInput(text=text, image_data=image_data),
            )
        )
        keys = [item.cache_key for item in output.mm_items]
        self.assertEqual(keys[0], keys[2])
        self.assertEqual(len({keys[0], keys[1], keys[3]}), 3)
        self.assertNotEqual(
            output.mm_items[0].pad_values, output.mm_items[1].pad_values
        )

    def test_scheduler_fallback_gives_no_positions(self):
        legacy, native = self._routes()
        text, input_ids = self._chat([[_image_part(), _image_part()]])
        image_data = [
            ImageData(url=self.images["square_224"]),
            ImageData(url=self.images["odd_333x217"]),
        ]
        output = self._run_all(legacy, native, text, input_ids, image_data)["native"]
        self.assertIsNone(output.mrope_positions)
        self.assertEqual(
            native.compute_mrope_positions(output.input_ids, output.mm_items),
            (None, None),
        )

    def test_checkpoint_with_mrope_section_rejects_images(self):
        hf_config = copy.deepcopy(self.hf_config)
        rope = {"rope_type": "default", "mrope_section": [16, 24, 24]}
        for key in ("rope_parameters", "rope_scaling"):
            if isinstance(hf_config.text_config, dict):
                hf_config.text_config[key] = rope
            else:
                setattr(hf_config.text_config, key, rope)
        server_args = self._publish({})
        register_token_space_models()
        native = get_mm_processor(hf_config, server_args, self.processor, None)
        self.addCleanup(native.shutdown)
        _, input_ids = self._chat([[_image_part()]])
        with self.assertRaisesRegex(ValueError, "mrope_section"):
            asyncio.run(
                native.process_mm_data_async(
                    image_data=[self.images["square_224"]], input_text=input_ids
                )
            )

    def test_bad_input_raises_value_error_like_legacy(self):
        legacy, native = self._routes()
        one_image = [[_image_part(), _text_part("Describe.")]]
        cases = {
            f"max_long_side_pixel={value!r}": (
                one_image,
                [ImageData(url=self.images["square_224"], max_long_side_pixel=value)],
            )
            for value in (0, 100, 113, 3612, 4000, True, "448", 448.0)
        }
        cases["aspect_ratio_250"] = (one_image, [_png(500, 2, 20)])
        cases["dict_source"] = (
            one_image,
            [{"url": self.images["square_224"], "max_long_side_pixel": 252}],
        )
        cases["undecodable"] = (
            one_image,
            ["data:image/png;base64," + base64.b64encode(b"not an image").decode()],
        )
        cases["fewer_images_than_placeholders"] = (
            [[_image_part(), _image_part()]],
            [self.images["square_224"]],
        )
        for name, (turns, image_data) in cases.items():
            text, input_ids = self._chat(turns)
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    asyncio.run(
                        native.process_mm_data_async(
                            image_data=image_data,
                            input_text=input_ids,
                            request_obj=GenerateReqInput(
                                text=text, image_data=image_data
                            ),
                        )
                    )
                for route_input in (text, list(input_ids)):
                    with self.assertRaises(ValueError):
                        asyncio.run(
                            legacy.process_mm_data_async(
                                image_data=image_data,
                                audio_data=None,
                                input_text=route_input,
                                request_obj=GenerateReqInput(
                                    text=text, image_data=image_data
                                ),
                            )
                        )

    def test_more_images_than_placeholders_is_rejected(self):
        _, native = self._routes()
        text, input_ids = self._chat([[_image_part()]])
        image_data = [self.images["square_224"], self.images["odd_333x217"]]
        with self.assertRaisesRegex(ValueError, "placeholders"):
            asyncio.run(
                native.process_mm_data_async(
                    image_data=image_data,
                    input_text=input_ids,
                    request_obj=GenerateReqInput(text=text, image_data=image_data),
                )
            )

    def test_video_request_is_rejected(self):
        _, native = self._routes()
        text, input_ids = self._chat([[{"type": "video"}, _text_part("Describe.")]])
        video_data = [VideoData(url="data:video/mp4;base64,AAAA")]
        with self.assertRaisesRegex(ValueError, "does not support video"):
            asyncio.run(
                native.process_mm_data_async(
                    input_text=input_ids,
                    request_obj=GenerateReqInput(text=text, video_data=video_data),
                )
            )

    def assert_same_output(self, actual, expected):
        actual, expected = (msgspec.structs.asdict(o) for o in (actual, expected))
        actual_items, expected_items = actual.pop("mm_items"), expected.pop("mm_items")
        actual.pop("padded_input_ids"), expected.pop("padded_input_ids")
        self.assert_same_fields(actual, expected, "output")
        self.assertEqual(len(actual_items), len(expected_items))
        for index, (item, reference) in enumerate(zip(actual_items, expected_items)):
            item, reference = (msgspec.structs.asdict(i) for i in (item, reference))
            for name in _CACHE_IDENTITY_ITEM_FIELDS:
                item.pop(name, None), reference.pop(name, None)
            self.assert_same_fields(item, reference, f"mm_items[{index}]")

    def assert_same_fields(self, actual, expected, where):
        self.assertEqual(actual.keys(), expected.keys(), where)
        for name in actual:
            self.assert_same_value(actual[name], expected[name], f"{where}.{name}")

    def assert_same_value(self, actual, expected, where):
        if isinstance(expected, torch.Tensor):
            self.assertIsInstance(actual, torch.Tensor, where)
            self.assertEqual(actual.dtype, expected.dtype, where)
            self.assertEqual(actual.shape, expected.shape, where)
            self.assertTrue(
                actual.contiguous().view(torch.uint8).numpy().tobytes()
                == expected.contiguous().view(torch.uint8).numpy().tobytes(),
                f"{where}: tensor bytes differ",
            )
        elif isinstance(expected, dict):
            self.assert_same_fields(actual, expected, where)
        elif isinstance(expected, (list, tuple)) and any(
            isinstance(v, torch.Tensor) for v in expected
        ):
            self.assertEqual(len(actual), len(expected), where)
            for index, (a, e) in enumerate(zip(actual, expected)):
                self.assert_same_value(a, e, f"{where}[{index}]")
        else:
            self.assertEqual(actual, expected, where)


class TestMiniMaxM31FlashTokenSpace(_MiniMaxM3TokenSpaceCase):
    repo = "MiniMaxAI/MiniMax-M3.1-Flash"
    revision = "ce7f4df87d2e05262f5775f373dac4772f134041"


class TestMiniMaxM3TokenSpace(_MiniMaxM3TokenSpaceCase):
    repo = "MiniMaxAI/MiniMax-M3"
    revision = "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe"


del _MiniMaxM3TokenSpaceCase

if __name__ == "__main__":
    unittest.main()
