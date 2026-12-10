import asyncio
import base64
import functools
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np
import torch
from PIL import Image

from sglang.srt.hf_transformers import get_config, get_processor
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.multimodal_processor import get_mm_processor
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
from sglang.srt.multimodal.token_space_mm_process.models.kimi_k3 import (
    KimiK3TokenSpaceProcessStrategy,
    KimiK3TokenSpaceServingSpec,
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

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_PROCESSOR_FILES = [
    "config.json",
    "configuration_kimi_k3.py",
    "preprocessor_config.json",
    "kimi_k3_processor.py",
    "kimi_k3_vision_processing.py",
    "media_utils.py",
    "encoding_k3.py",
    "tokenization_kimi.py",
    "tokenizer_config.json",
    "tiktoken.model",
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


def _smooth(width, height, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack(
        [
            127 + 120 * np.sin(x / max(width, 1) * 7 + y / max(height, 1) * 3),
            127 + 120 * np.cos(y / max(height, 1) * 5),
            (x / max(width - 1, 1) + y / max(height - 1, 1)) * 127,
        ],
        -1,
    )
    return np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)


def _png(width, height, seed=0):
    return _encode_image(Image.fromarray(_noise(width, height, seed)), "PNG")


def _jpeg(width, height, seed=0, **save_kwargs):
    return _encode_image(
        Image.fromarray(_smooth(width, height, seed)), "JPEG", **save_kwargs
    )


def _exif_jpeg(width, height, orientation, seed=0):
    exif = Image.Exif()
    exif[0x0112] = orientation
    return _jpeg(width, height, seed, exif=exif, quality=92)


def _rgba_png(width, height, seed=0):
    rgba = _noise(width, height, seed, channels=4)
    rgba[: height // 4, :, 3] = 0
    rgba[height // 4 : height // 2, :, 3] = 128
    return _encode_image(Image.fromarray(rgba), "PNG")


def _palette_png(width, height, seed=0, transparency=True):
    image = Image.fromarray(_smooth(width, height, seed)).convert(
        "P", palette=Image.Palette.ADAPTIVE, colors=32
    )
    if transparency:
        return _encode_image(image, "PNG", transparency=3)
    return _encode_image(image, "PNG")


def _grey_png(width, height, seed=0):
    return _encode_image(Image.fromarray(_noise(width, height, seed, 1)), "PNG")


def _la_png(width, height, seed=0):
    la = np.stack([_noise(width, height, seed, 1), _noise(width, height, seed + 1, 1)])
    return _encode_image(Image.fromarray(np.moveaxis(la, 0, -1), mode="LA"), "PNG")


def _cmyk_jpeg(width, height, seed=0):
    image = Image.fromarray(_noise(width, height, seed)).convert("CMYK")
    return _encode_image(image, "JPEG", quality=90)


def _grey16_png(width, height, seed=0):
    pixels = _noise(width, height, seed, 1).astype(np.uint16) * 257
    return _encode_image(Image.fromarray(pixels), "PNG")


_IMAGES = {
    "portrait_710x1010": lambda: _png(710, 1010, 1),
    "screen_1920x1080_jpeg": lambda: _jpeg(1920, 1080, 2, quality=90),
    "phone_1080x1920_jpeg_444": lambda: _jpeg(1080, 1920, 3, quality=95, subsampling=0),
    "square_224": lambda: _png(224, 224, 4),
    "odd_333x217": lambda: _png(333, 217, 5),
    "tiny_1x1": lambda: _png(1, 1, 6),
    "tiny_20x30": lambda: _png(20, 30, 7),
    "thin_14x3000": lambda: _png(14, 3000, 8),
    "strip_8000x20": lambda: _png(8000, 20, 9),
    "huge_4000x3000_jpeg": lambda: _jpeg(4000, 3000, 10, quality=85),
    "exif_rotated_jpeg": lambda: _exif_jpeg(640, 360, 6, 11),
    "exif_mirrored_jpeg": lambda: _exif_jpeg(500, 300, 5, 12),
    "rgba_png": lambda: _rgba_png(800, 600, 13),
    "palette_transparent_png": lambda: _palette_png(300, 200, 14),
    "palette_png": lambda: _palette_png(301, 199, 15, transparency=False),
    "grey_png": lambda: _grey_png(256, 512, 16),
    "la_png": lambda: _la_png(400, 300, 17),
    "cmyk_jpeg": lambda: _cmyk_jpeg(640, 480, 18),
    "grey16_png": lambda: _grey16_png(300, 200, 19),
}


def _image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


def _text_part(text):
    return {"type": "text", "text": text}


class _KimiK3TokenSpaceCase(CustomTestCase):
    repo = None
    revision = None
    causal_media_prefix = None

    @classmethod
    def setUpClass(cls):
        checkpoint = _checkpoint(cls.repo, cls.revision)
        cls.hf_config = get_config(checkpoint, trust_remote_code=True)
        cls.processor = get_processor(checkpoint, trust_remote_code=True)
        cls.tokenizer = cls.processor.tokenizer
        cls.images = {name: make() for name, make in _IMAGES.items()}

    def setUp(self):
        for target in (
            "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
            "sglang.srt.multimodal.media_io.is_cuda",
        ):
            cpu_only = patch(target, return_value=False)
            cpu_only.start()
            self.addCleanup(cpu_only.stop)

    def _publish(self, *, cache_mb=0, worker_num=1):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=cache_mb,
            mm_processor_worker_num=worker_num,
            enable_token_space_processor=True,
        )
        publish(server_args, role="test")
        return server_args

    def _native(self, worker_num=1):
        server_args = self._publish(worker_num=worker_num)
        register_token_space_models()
        native = get_mm_processor(
            self.hf_config,
            server_args,
            self.processor,
            None,
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        )
        self.addCleanup(native.shutdown)
        return native

    def _legacy(self, cache_mb):
        server_args = self._publish(cache_mb=cache_mb)
        legacy = KimiK3ImageProcessor(self.hf_config, server_args, self.processor, None)
        self.addCleanup(legacy.shutdown)
        legacy.bind_model_dtype(torch.bfloat16)
        return legacy

    def _chat(self, turns):
        messages, image_prompts = [], []
        for index, turn in enumerate(turns):
            if index:
                messages.append({"role": "assistant", "content": f"Answer {index}."})
            messages.append({"role": "user", "content": turn})
            image_prompts += [
                "<|media_pad|>" for part in turn if part["type"] == "image_url"
            ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            image_prompts=image_prompts,
        )

    def _run(self, processor, input_ids, image_data):
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=image_data,
                input_text=list(input_ids),
                request_obj=GenerateReqInput(
                    input_ids=list(input_ids), image_data=image_data
                ),
            )
        )
        processor.finalize_cache_identities(output)
        return output

    def _assert_native_matches_legacy(self, turns, image_data, native=None):
        native = native or self._native()
        input_ids = self._chat(turns)
        served = self._run(native, input_ids, image_data)
        self.assertEqual(len(served.mm_items), len(image_data))
        self.assertIs(served.causal_media_prefix, self.causal_media_prefix)
        for cache_mb in (0, 256):
            with self.subTest(legacy_preprocess_cache_mb=cache_mb):
                legacy = self._legacy(cache_mb)
                self.assert_same_output(
                    served, self._run(legacy, input_ids, image_data)
                )
        return served

    def test_registry_and_factory_select_the_kimi_strategy(self):
        register_token_space_models()
        self.assertIs(strategy_for(self.hf_config), KimiK3TokenSpaceProcessStrategy)
        self.assertIs(serving_spec_for(self.hf_config), KimiK3TokenSpaceServingSpec)
        native = self._native()
        legacy = self._legacy(0)
        self.assertIsInstance(native, TokenSpaceSGLangProcessor)
        self.assertEqual(vars(native.mm_tokens), vars(legacy.mm_tokens))
        strategy = native._core.strategy
        self.assertFalse(strategy.gpu_image_decode)
        self.assertFalse(strategy.apply_exif_orientation)
        self.assertFalse(strategy.discard_alpha_channel)
        self.assertEqual(
            strategy.resolve_media_options(
                self.processor, image_device="cuda:0", video_device="cuda:0"
            )[Modality.IMAGE],
            {},
        )

    def test_each_image_alone_matches_legacy(self):
        native = self._native()
        for name, url in self.images.items():
            for source in (ImageData(url=url), url):
                with self.subTest(image=name, source=type(source).__name__):
                    self._assert_native_matches_legacy(
                        [
                            [
                                _text_part("Look."),
                                _image_part(url),
                                _text_part("Describe."),
                            ]
                        ],
                        [source],
                        native,
                    )

    def test_several_images_adjacent_and_across_turns_match_legacy(self):
        names = list(self.images)
        urls = [self.images[name] for name in names]
        self._assert_native_matches_legacy(
            [[_image_part(url) for url in urls[:3]] + [_text_part("Compare.")]],
            urls[:3],
        )
        self._assert_native_matches_legacy(
            [
                [_text_part("First:"), _image_part(urls[10])],
                [_image_part(urls[12]), _text_part("and"), _image_part(urls[13])],
                [_text_part("Last."), _image_part(urls[16]), _image_part(urls[4])],
            ],
            [urls[10], urls[12], urls[13], urls[16], urls[4]],
        )

    def test_worker_threads_match_legacy(self):
        urls = [
            self.images[name]
            for name in ("screen_1920x1080_jpeg", "rgba_png", "exif_rotated_jpeg")
        ]
        self._assert_native_matches_legacy(
            [[_image_part(url) for url in urls] + [_text_part("Compare.")]],
            urls,
            self._native(worker_num=3),
        )

    def test_inserted_size_text_matches_legacy_encoding(self):
        from sglang.srt.multimodal.processors.kimi_k3 import (
            _expand_k3_image_prompt_token_ids,
        )

        native = self._native()
        strategy = native._core.strategy
        pad = self.hf_config.media_placeholder_token_id
        sizes = [
            (w, h) for w in (1, 7, 14, 99, 640, 1024, 8000) for h in (1, 33, 480, 9999)
        ]
        sizes += [(12345, 6789), (100000, 1)]
        features = {
            "image_sizes": torch.tensor(sizes),
            "num_image_tokens": torch.tensor([2] * len(sizes)),
        }
        ours = strategy.get_mm_token_expansion_spec(
            features,
            encode_expansion_text=functools.partial(
                self.tokenizer.encode, add_special_tokens=False
            ),
        )[pad]
        for size, expansion in zip(sizes, ours):
            with self.subTest(size=size):
                self.assertEqual(
                    expansion,
                    _expand_k3_image_prompt_token_ids(
                        [pad], pad, [2], [size], self.tokenizer
                    )
                    .flatten()
                    .tolist(),
                )

    def test_identity_separates_different_images_and_grids(self):
        native = self._native()
        source = Image.fromarray(_smooth(1000, 700, 30))
        stretched = source.resize((1400, 700))
        urls = [
            self.images["square_224"],
            self.images["odd_333x217"],
            self.images["square_224"],
            _encode_image(source, "PNG"),
            _encode_image(stretched, "PNG"),
        ]
        output = self._run(
            native,
            self._chat([[_image_part(url) for url in urls]]),
            urls,
        )
        keys = [item.cache_key for item in output.mm_items]
        self.assertEqual(keys[0], keys[2])
        self.assertEqual(len({keys[0], keys[1], keys[3], keys[4]}), 4)
        self.assertNotEqual(
            output.mm_items[0].pad_values, output.mm_items[1].pad_values
        )

    def test_scheduler_fallback_gives_no_positions(self):
        native = self._native()
        urls = [self.images["square_224"], self.images["odd_333x217"]]
        output = self._run(native, self._chat([[_image_part(u) for u in urls]]), urls)
        self.assertIsNone(output.mrope_positions)
        self.assertEqual(
            native.compute_mrope_positions(output.input_ids, output.mm_items),
            (None, None),
        )

    def test_placeholder_mismatch_raises_value_error_like_legacy(self):
        native = self._native()
        legacy = self._legacy(0)
        one = self.images["square_224"]
        cases = {
            "fewer_images": (
                [[_image_part(one), _image_part(one)]],
                [one],
            ),
            "more_images": ([[_image_part(one)]], [one, one]),
            "undecodable": (
                [[_image_part(one)]],
                ["data:image/png;base64," + base64.b64encode(b"not an image").decode()],
            ),
        }
        for name, (turns, image_data) in cases.items():
            input_ids = self._chat(turns)
            for route in (native, legacy):
                with (
                    self.subTest(case=name, route=type(route).__name__),
                    self.assertRaises(ValueError),
                ):
                    self._run(route, input_ids, image_data)

    def test_video_and_audio_requests_are_rejected(self):
        native = self._native()
        input_ids = self._chat([[_text_part("Describe.")]])
        for media, message in (
            ({"video_data": [VideoData(url="data:video/mp4;base64,AAAA")]}, "video"),
            ({"audio_data": ["data:audio/wav;base64,AAAA"]}, "audio"),
        ):
            with (
                self.subTest(media=message),
                self.assertRaisesRegex(ValueError, f"image input only, not {message}"),
            ):
                asyncio.run(
                    native.process_mm_data_async(
                        input_text=list(input_ids),
                        request_obj=GenerateReqInput(
                            input_ids=list(input_ids), **media
                        ),
                        audio_data=media.get("audio_data"),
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


class TestKimiK3TokenSpace(_KimiK3TokenSpaceCase):
    repo = "moonshotai/Kimi-K3"
    revision = "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b"
    causal_media_prefix = True


class TestKimiK31ProTokenSpace(_KimiK3TokenSpaceCase):
    repo = "moonshotai/Kimi-K3.1-Pro"
    revision = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
    causal_media_prefix = False


del _KimiK3TokenSpaceCase

if __name__ == "__main__":
    unittest.main()
