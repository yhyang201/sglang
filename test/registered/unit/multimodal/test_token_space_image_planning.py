import asyncio
import functools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from PIL import Image

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.hf_transformers import get_config, get_processor
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.multimodal_processor import get_mm_processor
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.multimodal.elided_media import ElidedImageRebuilder
from sglang.srt.multimodal.multimodal_processor_mixin import _tokenizer_of
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.serving_preprocessing import (
    resolve_hf_image_token_counts,
)
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
    QwenTokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

_CHECKPOINTS = {
    "Qwen2.5-VL": (
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "66285546d2b821cf421d4f5eb2576359d3770cd3",
    ),
    "Qwen3.5": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "GLM-5.3": ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"),
    "MiniMax-M3.1": (
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "ce7f4df87d2e05262f5775f373dac4772f134041",
    ),
    "MiniMax-M3": ("MiniMaxAI/MiniMax-M3", "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe"),
    "Kimi-K3": ("moonshotai/Kimi-K3", "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b"),
    "Kimi-K3.1": (
        "moonshotai/Kimi-K3.1-Pro",
        "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
    ),
    "DeepSeek-V4.1": (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "314113f8a7dadb388215396ba5fbee2c610a04d6",
    ),
}
_IMAGE_TEXT = {"GLM-5.3": "<|begin_of_image|><|image|><|end_of_image|>"}
_SIZES = (
    (1, 1),
    (20, 30),
    (64, 64),
    (90, 120),
    (224, 224),
    (256, 512),
    (300, 200),
    (301, 199),
    (333, 217),
    (360, 640),
    (448, 448),
    (500, 300),
    (640, 480),
    (710, 1010),
    (800, 600),
    (1080, 1920),
    (1280, 720),
    (1920, 1080),
    (4000, 3000),
    (6000, 4000),
    (1, 201),
    (14, 3000),
    (3000, 14),
    (1, 1000),
    (2000, 3),
    (7000, 50),
    (8000, 20),
)
_ADJACENT_SIZES = ((333, 217), (1920, 1080), (20, 30))
_OUTPUT_FIELDS = (
    "im_token_id",
    "im_start_id",
    "im_end_id",
    "video_token_id",
    "audio_token_id",
    "has_causal_image_positions",
    "causal_media_prefix",
)


@functools.cache
def _checkpoint(name):
    from huggingface_hub import snapshot_download

    repo, revision = _CHECKPOINTS[name]
    try:
        return snapshot_download(
            repo,
            revision=revision,
            allow_patterns=["*.json", "*.jinja", "*.txt", "*.py", "*.model"],
        )
    except Exception as error:
        raise unittest.SkipTest(f"{repo} processor files unavailable: {error}")


@functools.cache
def _hf(name):
    checkpoint = _checkpoint(name)
    return (
        get_config(checkpoint, trust_remote_code=True),
        get_processor(checkpoint, trust_remote_code=True),
    )


def _blank(size):
    return Image.new("RGB", size)


def _flat(value):
    return torch.as_tensor(value).flatten().tolist()


def _item_fields(item):
    return {name: _flat(value) for name, value in item.model_specific_data.items()}


class TestTokenSpaceImagePlanning(CustomTestCase):
    def _publish(self, *, mm_process_config=None, enable_token_space_processor=True):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config=mm_process_config or {},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            mm_processor_worker_num=1,
            enable_token_space_processor=enable_token_space_processor,
        )
        publish(server_args, role="test")
        return server_args

    def _served(self, name, *, mm_process_config=None):
        hf_config, hf_processor = _hf(name)
        server_args = self._publish(mm_process_config=mm_process_config)
        register_token_space_models()
        processor = get_mm_processor(
            hf_config,
            server_args,
            hf_processor,
            None,
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        )
        self.addCleanup(processor.shutdown)
        self.assertIsInstance(processor, TokenSpaceSGLangProcessor)
        return processor

    def _prompt(self, name, processor, text):
        _, hf_processor = _hf(name)
        image_text = _IMAGE_TEXT.get(name, processor.mm_tokens.image_token)
        return _tokenizer_of(hf_processor).encode(
            text.replace("<image>", image_text), add_special_tokens=False
        )

    def _process(self, processor, input_ids, images):
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=images,
                input_text=list(input_ids),
                request_obj=GenerateReqInput(
                    input_ids=list(input_ids), image_data=images
                ),
            )
        )
        processor.finalize_cache_identities(output)
        return output

    def _rebuild(self, processor, input_ids, image_sizes):
        rebuilder = ElidedImageRebuilder(
            mm_processor=processor, disaggregation_mode=DisaggregationMode.DECODE
        )
        return rebuilder.rebuild(
            input_ids=input_ids, image_sizes=[list(size) for size in image_sizes]
        )

    def test_plan_matches_processing_a_blank_image_of_each_size(self):
        for name in _CHECKPOINTS:
            processor = self._served(name)
            input_ids = self._prompt(name, processor, "Look: <image> Now.")
            for size in _SIZES:
                with self.subTest(checkpoint=name, size=size):
                    try:
                        output = self._process(processor, input_ids, [_blank(size)])
                    except ValueError as error:
                        with self.assertRaises(ValueError) as planned:
                            processor.plan_images([size])
                        self.assertIn(str(error), str(planned.exception))
                        continue
                    (plan,) = processor.plan_images([size])
                    placeholder = input_ids.index(plan.image_token_id)
                    self.assertEqual(
                        output.input_ids,
                        input_ids[:placeholder]
                        + list(plan.expansion)
                        + input_ids[placeholder + 1 :],
                    )
                    (item,) = output.mm_items
                    self.assertEqual(
                        plan.num_tokens,
                        sum(end - start + 1 for start, end in item.offsets),
                    )
                    self.assertEqual(
                        {k: _flat(v) for k, v in plan.item_fields.items()},
                        _item_fields(item),
                    )

    def test_decode_rebuild_matches_processing_the_images(self):
        for name in _CHECKPOINTS:
            processor = self._served(name)
            for text in (
                "A <image><image> B <image> C",
                "A <image> B <image> C <image>",
            ):
                with self.subTest(checkpoint=name, prompt=text):
                    input_ids = self._prompt(name, processor, text)
                    real = self._process(
                        processor, input_ids, [_blank(s) for s in _ADJACENT_SIZES]
                    )
                    rebuilt = self._rebuild(processor, real.input_ids, _ADJACENT_SIZES)
                    again = self._rebuild(processor, real.input_ids, _ADJACENT_SIZES)
                    self.assertEqual(rebuilt.input_ids, real.input_ids)
                    for field in _OUTPUT_FIELDS:
                        self.assertEqual(
                            getattr(rebuilt, field), getattr(real, field), field
                        )
                    for positions in ("mrope_positions", "mrope_position_delta"):
                        expected = getattr(real, positions)
                        if expected is None:
                            self.assertIsNone(getattr(rebuilt, positions))
                        else:
                            self.assertTrue(
                                torch.equal(getattr(rebuilt, positions), expected)
                            )
                    self.assertEqual(len(rebuilt.mm_items), len(real.mm_items))
                    for built, served, other in zip(
                        rebuilt.mm_items, real.mm_items, again.mm_items
                    ):
                        self.assertEqual(built.modality, served.modality)
                        self.assertEqual(built.offsets, served.offsets)
                        self.assertEqual(_item_fields(built), _item_fields(served))
                        self.assertIsNone(built.feature)
                        self.assertEqual(
                            built.processor_fingerprint, served.processor_fingerprint
                        )
                        self.assertEqual(len(built.identity), 32)
                        self.assertNotEqual(built.identity, served.identity)
                        self.assertNotEqual(built.identity, other.identity)

    def test_decode_rebuild_rejects_ids_that_do_not_hold_the_planned_images(self):
        sizes = list(_ADJACENT_SIZES)
        for name in _CHECKPOINTS:
            processor = self._served(name)
            input_ids = self._prompt(name, processor, "A <image> B <image> C <image>")
            real = self._process(processor, input_ids, [_blank(s) for s in sizes])
            for image_sizes, message in (
                (sizes[:2], r"image tokens after the last of the 2 image\(s\)"),
                (sizes + [(20, 30)], r"^image 3 expands to"),
                (sizes[:2] + [(1920, 1080)], r"^image 2 expands to"),
                ([], "lists no image"),
            ):
                with self.subTest(checkpoint=name, image_sizes=image_sizes):
                    with self.assertRaisesRegex(ValueError, message):
                        self._rebuild(processor, real.input_ids, image_sizes)
            with self.assertRaisesRegex(ValueError, "needs input_ids"):
                self._rebuild(processor, None, sizes)
        processor = self._served("Kimi-K3")
        input_ids = self._prompt("Kimi-K3", processor, "A <image> B <image> C <image>")
        real = self._process(processor, input_ids, [_blank(s) for s in sizes])
        swapped = [sizes[0], tuple(reversed(sizes[1])), sizes[2]]
        with self.assertRaisesRegex(ValueError, r"expansion of image 1\b"):
            self._rebuild(processor, real.input_ids, swapped)
        processor = self._served("Qwen3.5")
        input_ids = self._prompt("Qwen3.5", processor, "A <image> B <image> C <image>")
        real = self._process(processor, input_ids, [_blank(s) for s in sizes])
        with self.assertRaisesRegex(ValueError, r"^image 1 \(14x3000\): "):
            self._rebuild(processor, real.input_ids, [sizes[0], (14, 3000), sizes[2]])

    def test_image_token_counts_come_from_the_plan(self):
        images = [_blank(size) for size in _SIZES if max(size) / min(size) <= 200]
        for name in _CHECKPOINTS:
            processor = self._served(name)
            with self.subTest(checkpoint=name):
                self.assertEqual(
                    processor.resolve_image_token_counts(images),
                    [
                        plan.num_tokens
                        for plan in processor.plan_images([i.size for i in images])
                    ],
                )
        for name in ("Qwen2.5-VL", "Qwen3.5"):
            processor = self._served(name)
            _, hf_processor = _hf(name)
            with self.subTest(checkpoint=name):
                self.assertEqual(
                    processor.resolve_image_token_counts(images),
                    resolve_hf_image_token_counts(hf_processor, images),
                )

    def test_router_image_expansion_needs_planning_and_no_image_config(self):
        for name in _CHECKPOINTS:
            with self.subTest(checkpoint=name):
                self.assertIs(self._served(name).router_image_expansion, True)
                overridden = self._served(
                    name, mm_process_config={"image": {"max_pixels": 1 << 20}}
                )
                self.assertIs(overridden.plans_images, True)
                self.assertIs(overridden.router_image_expansion, False)

        class _Unplanned(QwenTokenSpaceProcessStrategy):
            plan_image = TokenSpaceProcessStrategy.plan_image

        hf_config, hf_processor = _hf("Qwen3.5")
        server_args = self._publish()
        unplanned = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            _Unplanned, QwenTokenSpaceServingSpec
        )(hf_config, server_args, hf_processor, None)
        self.addCleanup(unplanned.shutdown)
        self.assertIs(unplanned.plans_images, False)
        self.assertIs(unplanned.router_image_expansion, False)
        with self.assertRaisesRegex(ValueError, "does not plan images"):
            unplanned.resolve_image_token_counts([_blank((64, 64))])

    def _tokenize(self, mm_processor, disaggregation_mode, request):
        hf_config, _ = _hf("Qwen3.5")
        tokenizer_manager = TokenizerManager.__new__(TokenizerManager)
        tokenizer_manager.model_config = SimpleNamespace(hf_config=hf_config)
        tokenizer_manager.served_model_name = "test-model"
        tokenizer_manager.mm_processor = mm_processor
        tokenizer_manager.disaggregation_mode = disaggregation_mode
        tokenizer_manager.init_elided_image_rebuilder()
        tokenizer_manager._validate_one_request = Mock()
        tokenizer_manager._create_tokenized_object = Mock()
        asyncio.run(tokenizer_manager._tokenize_one_request(request))
        return tokenizer_manager._create_tokenized_object.call_args.args[4]

    def test_only_a_planning_decode_engine_takes_image_sizes(self):
        processor = self._served("Qwen3.5")
        input_ids = self._prompt("Qwen3.5", processor, "A <image> B")
        size = (333, 217)
        real = self._process(processor, input_ids, [_blank(size)])

        def request(image_sizes):
            return GenerateReqInput(input_ids=real.input_ids, image_sizes=image_sizes)

        rebuilt = self._tokenize(
            processor, DisaggregationMode.DECODE, request([list(size)])
        )
        self.assertEqual(rebuilt.mm_items[0].offsets, real.mm_items[0].offsets)
        self.assertTrue(torch.equal(rebuilt.mrope_positions, real.mrope_positions))
        for mode in DisaggregationMode:
            with self.subTest(mode=mode, image_sizes=None):
                self.assertIsNone(self._tokenize(processor, mode, request(None)))
            if mode != DisaggregationMode.DECODE:
                with self.subTest(mode=mode):
                    with self.assertRaisesRegex(ValueError, "can rebuild them"):
                        self._tokenize(processor, mode, request([list(size)]))
        hf_config, hf_processor = _hf("Qwen3.5")
        server_args = self._publish(enable_token_space_processor=False)
        legacy = QwenVLImageProcessor(hf_config, server_args, hf_processor, None)
        self.addCleanup(legacy.shutdown)
        for mm_processor in (legacy, None):
            with self.subTest(mm_processor=type(mm_processor).__name__):
                with self.assertRaisesRegex(ValueError, "can rebuild them"):
                    self._tokenize(
                        mm_processor, DisaggregationMode.DECODE, request([list(size)])
                    )
                self.assertIsNone(
                    self._tokenize(
                        mm_processor, DisaggregationMode.DECODE, request(None)
                    )
                )


if __name__ == "__main__":
    unittest.main()
