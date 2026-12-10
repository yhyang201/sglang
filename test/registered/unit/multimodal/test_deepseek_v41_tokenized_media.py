"""CPU parity of the DeepSeek-V4.1 token-space strategy with the legacy processor; no weights.

serving   the flag selects this strategy for the checkpoint's architecture; served output
          == legacy PIL backend: every output field, and items, offsets, patches, grids,
          per-item storage, mm_tokens; PNG, JPEG and RGBA, an exact, padded, upscaled,
          stretched and token-capped resize, and two adjacent images; the trainer's output
          holds model inputs and the legacy spans
          -> test_serving_output_matches_legacy_processor
hashes    transposed solid images have equal patches, but their grids and spans differ
          -> test_transposed_images_get_different_hashes
config    a later edit to hf_config changes no patches; features stay on the CPU under a
          trainer's default device
          -> test_vision_config_is_read_once_at_construction,
             test_features_stay_on_the_cpu_under_a_default_device
turns     a later turn adds one image behind the expanded prefix
          -> test_partial_expansion_adds_the_new_turns_image
mrope     the scheduler's M-RoPE fallback returns none for two images
          -> test_scheduler_mrope_fallback_takes_two_images
media     video and audio are request errors; a GPU image device is rejected, in the
          config or per call; a text-only checkpoint takes text and rejects images
          -> test_video_and_audio_are_rejected, test_gpu_image_options_are_rejected,
             test_text_only_checkpoint_rejects_images
checkpoint DeepSeek-V4.1-Flash's own config and tokenizer: served output == legacy with the
          PIL and the Rust backend over a spread of images, alone, adjacent and with turns;
          DeepSeek-V4 text-only checkpoints build no multimodal processor
          -> TestDeepseekV41FlashCheckpoint
"""

import asyncio
import base64
import functools
import io
import unittest
from unittest.mock import patch

import msgspec
import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, models
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hf_transformers import get_config, get_processor
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.multimodal_processor import get_mm_processor
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.token_space_mm_process.models.deepseek_v41 import (
    DeepseekV41TokenSpaceProcessStrategy,
    DeepseekV41TokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.processor import TokenSpaceProcessor
from sglang.srt.multimodal.token_space_mm_process.registry import (
    TOKEN_SPACE_SERVING_SPEC_MAPPING,
    TOKEN_SPACE_STRATEGY_MAPPING,
    register_token_space_models,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

# The checkpoint's spelling; DeepseekV41Config normalizes it to DeepseekV4ForCausalLM.
ARCH = "DeepseekV41ForCausalLM"
IMAGE = 129264
VOCAB = {"[UNK]": 0, "hi": 1, "there": 2, "<image>": IMAGE}


def _tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]")),
        unk_token="[UNK]",
    )


def _config(**overrides):
    # 4 px patches in 8 px token cells keep the grids small; each resize depends on ratios only.
    return DeepseekV41Config(
        **{
            "architectures": [ARCH],
            "vision_n_layers": 1,
            "image_token_id": IMAGE,
            "vision_patch_size": 4,
            "vision_downsample_ratio": 2,
            "vision_max_n_token": 40,
            "vision_min_pixels": 256,
            "vision_max_wh_ratio": 4,
            **overrides,
        }
    )


def _image(width, height, seed, format, mode="RGB"):
    pixels = np.random.RandomState(seed).rand(height, width, len(mode)) * 255
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype("uint8"), mode).save(buffer, format=format)
    return buffer.getvalue()


def _solid_png(width, height):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


class TestDeepseekV41TokenSpace(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
            enable_token_space_processor=True,
        )
        publish(self.server_args, role="test")
        self.tokenizer = _tokenizer()
        self.images = [
            _image(16, 16, 1, "PNG"),
            _image(24, 10, 2, "JPEG"),
            _image(20, 20, 3, "PNG", mode="RGBA"),
            _image(8, 8, 4, "PNG"),
            _image(64, 8, 5, "PNG"),
            _image(80, 60, 6, "PNG"),
        ]

    def _processors(self):
        # image_processor_backend pins legacy to PIL, the backend the strategy uses.
        legacy = DeepseekV41ImageProcessor(
            _config(), self.server_args, self.tokenizer, None
        )
        self.addCleanup(legacy.shutdown)
        # Serving's own discovery, undone afterwards so later tests see the registries as before.
        for mapping in (TOKEN_SPACE_STRATEGY_MAPPING, TOKEN_SPACE_SERVING_SPEC_MAPPING):
            registry = patch.dict(mapping)
            registry.start()
            self.addCleanup(registry.stop)
        register_token_space_models()
        served = get_mm_processor(_config(), self.server_args, self.tokenizer, None)
        self.addCleanup(served.shutdown)
        return legacy, served

    def _legacy_output(self, legacy, input_ids, images):
        return asyncio.run(
            legacy.process_mm_data_async(
                image_data=list(images),
                input_text=input_ids,
                request_obj=GenerateReqInput(input_ids=input_ids),
            )
        )

    def assert_same_media(self, served, legacy):
        fields, legacy_fields = (msgspec.structs.asdict(o) for o in (served, legacy))
        # Items are compared one by one below.
        del fields["mm_items"], legacy_fields["mm_items"]
        self.assertEqual(fields, legacy_fields)
        self.assertEqual(len(served.mm_items), len(legacy.mm_items))
        for item, reference in zip(served.mm_items, legacy.mm_items):
            self.assertEqual(item.modality, reference.modality)
            self.assertEqual(item.offsets, reference.offsets)
            self.assertEqual(item.feature.dtype, reference.feature.dtype)
            self.assertTrue(torch.equal(item.feature, reference.feature))
            # Inline IPC pickles a tensor's whole storage, so each item owns its own.
            self.assertEqual(
                item.feature.untyped_storage().nbytes(), item.feature.nbytes
            )
            item, reference = (msgspec.structs.asdict(i) for i in (item, reference))
            self.assertEqual(
                item["model_specific_data"], reference["model_specific_data"]
            )
            # The model reads the grids as ints; a 0-d tensor would compare equal.
            self.assertEqual(
                {k: type(v) for k, v in item["model_specific_data"].items()},
                {k: type(v) for k, v in reference["model_specific_data"].items()},
            )

    def test_serving_output_matches_legacy_processor(self):
        """Exact, padded, RGBA, upscaled, stretched and token-capped images; the last two adjacent."""
        legacy, served = self._processors()
        self.assertIs(type(served._core.strategy), DeepseekV41TokenSpaceProcessStrategy)
        self.assertIs(type(served._serving_spec), DeepseekV41TokenSpaceServingSpec)
        # /v1/decisions validates image markers through mm_tokens.
        self.assertEqual(vars(served.mm_tokens), vars(legacy.mm_tokens))
        input_ids = [1, IMAGE, 2, IMAGE, 1, IMAGE, 2, IMAGE, 1, IMAGE, IMAGE]

        served_output = asyncio.run(
            served.process_mm_data_async(image_data=self.images, input_text=input_ids)
        )
        legacy_output = self._legacy_output(legacy, input_ids, self.images)
        trainer_output = asyncio.run(
            served._core.process(self.images, input_ids=input_ids)
        )

        self.assert_same_media(served_output, legacy_output)
        # A trainer gets model inputs only, and each image's legacy span, half-open.
        self.assertNotIn("num_image_tokens", trainer_output)
        self.assertEqual(
            trainer_output["mm_spans"],
            [
                [(start, end + 1) for start, end in item.offsets]
                for item in legacy_output.mm_items
            ],
        )

    def test_transposed_images_get_different_hashes(self):
        """A solid 32x16 and 16x32 image have equal patches but spans of 12 and 14 tokens."""
        _, served = self._processors()
        output = asyncio.run(
            served.process_mm_data_async(
                image_data=[_solid_png(32, 16), _solid_png(16, 32)],
                input_text=[IMAGE, 1, IMAGE],
            )
        )
        wide, tall = output.mm_items
        self.assertTrue(torch.equal(wide.feature, tall.feature))
        self.assertNotEqual(wide.hash, tall.hash)

    def test_vision_config_is_read_once_at_construction(self):
        """The patches come from a snapshot of the vision config; a caller editing hf_config
        afterwards does not change them."""
        config = _config()
        processor = TokenSpaceProcessor.for_strategy(
            DeepseekV41TokenSpaceProcessStrategy
        )(config, self.tokenizer)
        self.addCleanup(processor.shutdown)
        config.vision_max_n_token = 16
        output = asyncio.run(processor.process(self.images[5:], input_ids=[IMAGE]))
        # 80x60 under the 40-token cap the processor was built with, not 10 under 16.
        self.assertEqual(output["input_ids"].shape[-1], 26)

    def test_features_stay_on_the_cpu_under_a_default_device(self):
        """A trainer may set a default torch device; the features still come out on the
        CPU, or a cache hit and a miss would not merge."""
        strategy = DeepseekV41TokenSpaceProcessStrategy(_config(), self.tokenizer)
        image = strategy.load_image(self.images[0])
        with torch.device("meta"):
            features = strategy.process_image(image, None, {})
        self.assertEqual(
            {name: value.device.type for name, value in features.items()},
            dict.fromkeys(features, "cpu"),
        )

    def test_partial_expansion_adds_the_new_turns_image(self):
        """The second turn resends every image; only the placeholder after the prefix expands."""
        legacy, served = self._processors()
        first_turn = asyncio.run(
            served._core.process(self.images[:1], input_ids=[1, IMAGE, 2])
        )
        prefix = first_turn["input_ids"].flatten().tolist()
        second_turn = asyncio.run(
            served._core.process(
                self.images[:2],
                input_ids=prefix + [1, IMAGE],
                mm_token_expansion_start_len=len(prefix),
            )
        )
        legacy_output = self._legacy_output(
            legacy, [1, IMAGE, 2, 1, IMAGE], self.images[:2]
        )
        self.assertEqual(
            second_turn["input_ids"].flatten().tolist(), legacy_output.input_ids
        )
        self.assertEqual(
            second_turn["mm_spans"],
            [
                [(start, end + 1) for start, end in item.offsets]
                for item in legacy_output.mm_items
            ],
        )
        self.assertTrue(
            torch.equal(
                second_turn["pixel_values"],
                torch.cat([item.feature for item in legacy_output.mm_items]),
            )
        )

    def test_scheduler_mrope_fallback_takes_two_images(self):
        """The scheduler asks every request without M-RoPE positions for them;
        a model without M-RoPE must answer none for two images, not raise."""
        _, served = self._processors()
        output = asyncio.run(
            served.process_mm_data_async(
                image_data=self.images[:2], input_text=[IMAGE, 1, IMAGE]
            )
        )
        self.assertEqual(
            served.compute_mrope_positions(output.input_ids, output.mm_items),
            (None, None),
        )

    def test_video_and_audio_are_rejected(self):
        """Legacy reads images only; other media must be a request error, not a server error."""
        _, served = self._processors()
        for media in ({"video_data": [b"\x00"]}, {"audio_data": [b"\x00"]}):
            with (
                self.subTest(media=list(media)),
                self.assertRaisesRegex(ValueError, "image input only"),
            ):
                asyncio.run(
                    served.process_mm_data_async(
                        image_data=self.images[:1], input_text=[1, IMAGE], **media
                    )
                )

    def test_text_only_checkpoint_rejects_images(self):
        """DeepseekV4ForCausalLM also names text-only checkpoints; serving never builds the
        strategy for one, but a trainer that does must get text through."""
        for name, config in (
            ("no vision layers", _config(vision_n_layers=0)),
            ("language model only", _config(language_model_only=True)),
            # A DeepSeek-V4 config, without any V4.1 vision field.
            (
                "DeepSeek-V4",
                PretrainedConfig(
                    architectures=["DeepseekV4ForCausalLM"],
                    name_or_path=_config().name_or_path,
                ),
            ),
        ):
            processor = TokenSpaceProcessor.for_strategy(
                DeepseekV41TokenSpaceProcessStrategy
            )(config, self.tokenizer)
            self.addCleanup(processor.shutdown)
            with self.subTest(name):
                output = asyncio.run(processor.process(input_ids=[1, 2]))
                self.assertEqual(output["input_ids"].flatten().tolist(), [1, 2])
                with self.assertRaisesRegex(ValueError, "no vision tower"):
                    asyncio.run(
                        processor.process(self.images[:1], input_ids=[1, IMAGE])
                    )

    def test_gpu_image_options_are_rejected(self):
        """Patches are made from PIL images on the CPU; a GPU device would be ignored,
        so it is an error, in the config or per call."""
        with self.assertRaisesRegex(ValueError, r"\['device'\] must be 'cpu'"):
            DeepseekV41TokenSpaceProcessStrategy(
                _config(),
                self.tokenizer,
                mm_process_config={"image": {"device": "cuda:0"}},
            )
        # An explicit null leaves the device unset, as elsewhere in the framework.
        DeepseekV41TokenSpaceProcessStrategy(
            _config(), self.tokenizer, mm_process_config={"image": {"device": None}}
        )
        processor = TokenSpaceProcessor.for_strategy(
            DeepseekV41TokenSpaceProcessStrategy
        )(_config(), self.tokenizer)
        self.addCleanup(processor.shutdown)
        with self.assertRaisesRegex(ValueError, "image_device must be 'cpu'"):
            asyncio.run(
                processor.process(
                    self.images[:1], input_ids=[IMAGE], image_device="cuda:0"
                )
            )


_FLASH = ("deepseek-ai/DeepSeek-V4.1-Flash", "314113f8a7dadb388215396ba5fbee2c610a04d6")
_TEXT_ONLY = {
    "DeepSeek-V4-Flash": (
        "deepseek-ai/DeepSeek-V4-Flash",
        "60d8d70770c6776ff598c94bb586a859a38244f1",
    ),
    "DeepSeek-V4-Pro": (
        "deepseek-ai/DeepSeek-V4-Pro",
        "b5968e9190ef611bbf34a7229255be88a0e937c1",
    ),
}


@functools.cache
def _checkpoint(repo, revision):
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            repo,
            revision=revision,
            allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json"],
        )
    except Exception as error:
        raise unittest.SkipTest(f"{repo} config files unavailable: {error}")


def _data_url(width, height, seed, format="PNG", mode="RGB", **save_kwargs):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (height, width, len(mode)), dtype=np.uint8)
    image = Image.fromarray(pixels if len(mode) > 1 else pixels[..., 0], mode)
    buffer = io.BytesIO()
    image.save(buffer, format=format, **save_kwargs)
    mime = "jpeg" if format == "JPEG" else format.lower()
    return f"data:image/{mime};base64," + base64.b64encode(buffer.getvalue()).decode()


def _exif_jpeg(width, height, orientation, seed):
    exif = Image.Exif()
    exif[0x0112] = orientation
    return _data_url(width, height, seed, "JPEG", exif=exif, quality=92)


def _palette_png(width, height, seed):
    rng = np.random.default_rng(seed)
    image = Image.fromarray(
        rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    ).convert("P", palette=Image.Palette.ADAPTIVE, colors=32)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", transparency=3)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


_FLASH_IMAGES = {
    "tiny_1x1": lambda: _data_url(1, 1, 1),
    "small_20x30": lambda: _data_url(20, 30, 2),
    "square_224": lambda: _data_url(224, 224, 3),
    "odd_333x217": lambda: _data_url(333, 217, 4),
    "vga_jpeg": lambda: _data_url(640, 480, 5, "JPEG", quality=90),
    "screen_1920x1080": lambda: _data_url(1920, 1080, 6),
    "phone_1080x1920_jpeg": lambda: _data_url(1080, 1920, 7, "JPEG", quality=85),
    "huge_4000x3000": lambda: _data_url(4000, 3000, 8),
    "column_1x1000": lambda: _data_url(1, 1000, 9),
    "row_2000x3": lambda: _data_url(2000, 3, 10),
    "strip_7000x50": lambda: _data_url(7000, 50, 11),
    "rgba": lambda: _data_url(800, 600, 12, mode="RGBA"),
    "grey": lambda: _data_url(256, 512, 13, mode="L"),
    "palette": lambda: _palette_png(300, 200, 14),
    "cmyk_jpeg": lambda: _data_url(640, 480, 15, "JPEG", mode="CMYK", quality=90),
    "exif_rotated_jpeg": lambda: _exif_jpeg(640, 360, 6, 16),
}


class TestDeepseekV41FlashCheckpoint(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        checkpoint = _checkpoint(*_FLASH)
        cls.hf_config = get_config(checkpoint, trust_remote_code=True)
        cls.processor = get_processor(checkpoint, trust_remote_code=True)
        cls.image_token = cls.processor.convert_ids_to_tokens(
            cls.hf_config.image_token_id
        )
        cls.images = {name: make() for name, make in _FLASH_IMAGES.items()}

    def _routes(self, backend):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend=backend,
            mm_processor_worker_num=2,
            enable_token_space_processor=True,
        )
        publish(server_args, role="test")
        for mapping in (TOKEN_SPACE_STRATEGY_MAPPING, TOKEN_SPACE_SERVING_SPEC_MAPPING):
            registry = patch.dict(mapping)
            registry.start()
            self.addCleanup(registry.stop)
        register_token_space_models()
        legacy = DeepseekV41ImageProcessor(
            self.hf_config, server_args, self.processor, None
        )
        self.addCleanup(legacy.shutdown)
        served = get_mm_processor(self.hf_config, server_args, self.processor, None)
        self.addCleanup(served.shutdown)
        return legacy, served

    def _ids(self, text):
        return self.processor.encode(
            text.replace("<image>", self.image_token), add_special_tokens=False
        )

    def _assert_served_matches_legacy(self, legacy, served, text, image_data):
        input_ids = self._ids(text)
        served_output = asyncio.run(
            served.process_mm_data_async(
                image_data=image_data,
                input_text=input_ids,
                request_obj=GenerateReqInput(input_ids=input_ids),
            )
        )
        legacy_output = asyncio.run(
            legacy.process_mm_data_async(
                image_data=image_data,
                input_text=input_ids,
                request_obj=GenerateReqInput(input_ids=input_ids),
            )
        )
        served.finalize_cache_identities(served_output)
        legacy.finalize_cache_identities(legacy_output)
        TestDeepseekV41TokenSpace.assert_same_media(self, served_output, legacy_output)

    def test_registry_selects_the_strategy_for_the_checkpoint(self):
        legacy, served = self._routes("pil")
        self.assertIsInstance(served, TokenSpaceSGLangProcessor)
        self.assertIs(type(served._core.strategy), DeepseekV41TokenSpaceProcessStrategy)
        self.assertEqual(vars(served.mm_tokens), vars(legacy.mm_tokens))

    def test_each_image_alone_matches_legacy(self):
        for backend in ("pil", "auto"):
            legacy, served = self._routes(backend)
            if backend == "auto" and legacy.preprocess_backend != "rust":
                continue
            for name, url in self.images.items():
                for source in (ImageData(url=url), url):
                    with self.subTest(
                        backend=legacy.preprocess_backend,
                        image=name,
                        source=type(source).__name__,
                    ):
                        self._assert_served_matches_legacy(
                            legacy, served, "User: look <image> describe.", [source]
                        )

    def test_several_images_adjacent_and_across_turns_match_legacy(self):
        names = list(self.images)
        for backend in ("pil", "auto"):
            legacy, served = self._routes(backend)
            if backend == "auto" and legacy.preprocess_backend != "rust":
                continue
            for text, picked in (
                ("<image><image><image> compare.", names[2:5]),
                ("a <image> b <image><image> c", names[5:8]),
                (
                    "User: first <image> Assistant: ok. User: <image> and <image>"
                    " Assistant: ok. User: last <image><image>",
                    names[8:13],
                ),
            ):
                with self.subTest(backend=legacy.preprocess_backend, text=text):
                    self._assert_served_matches_legacy(
                        legacy,
                        served,
                        text,
                        [ImageData(url=self.images[name]) for name in picked],
                    )

    def test_text_only_deepseek_v4_builds_no_multimodal_processor(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                model_impl="sglang",
                enable_token_space_processor=True,
            ),
            role="test",
        )
        register_token_space_models()
        flash = ModelConfig(model_path=_checkpoint(*_FLASH))
        self.assertTrue(flash.is_multimodal)
        for name, checkpoint in _TEXT_ONLY.items():
            with self.subTest(name):
                model_config = ModelConfig(model_path=_checkpoint(*checkpoint))
                self.assertEqual(
                    model_config.hf_config.architectures, ["DeepseekV4ForCausalLM"]
                )
                self.assertFalse(model_config.is_multimodal)


if __name__ == "__main__":
    unittest.main()
