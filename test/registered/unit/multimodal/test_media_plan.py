import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    Glm5NextImageProcessor,
    Glm5NextProcessor,
    Glm5NextVideoProcessor,
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.image_utils import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD

from sglang.srt.environ import envs
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
    QwenTokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

QWEN_TOKENS = {
    101: "<|image_pad|>",
    102: "<|video_pad|>",
    104: "<|vision_start|>",
    105: "<|vision_end|>",
    106: "<|im_end|>",
}
GLM_TOKENS = {
    201: "<|image|>",
    202: "<|video|>",
    203: "<|begin_of_image|>",
    204: "<|end_of_image|>",
    205: "<|begin_of_video|>",
    206: "<|end_of_video|>",
    207: "<|endoftext|>",
}
MROPE = {"mrope_section": [24, 20, 20], "rope_theta": 5000000.0}

QwenTokenSpaceProcessor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
    QwenTokenSpaceProcessStrategy, QwenTokenSpaceServingSpec
)


def _tokenizer(special_tokens, eos_token):
    tokens = ["[UNK]", "[PAD]"] + [
        f"unused_{i}" for i in range(2, max(special_tokens) + 1)
    ]
    for token_id, text in special_tokens.items():
        tokens[token_id] = text
    backend = Tokenizer(
        models.WordLevel(
            {text: token_id for token_id, text in enumerate(tokens)},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token=eos_token,
        additional_special_tokens=[
            text for text in special_tokens.values() if text != eos_token
        ],
    )


def _qwen_hf_processor(image_processor=None):
    vision_kwargs = {
        "patch_size": 16,
        "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    }
    return Qwen3VLProcessor(
        tokenizer=_tokenizer(QWEN_TOKENS, "<|im_end|>"),
        image_processor=image_processor or Qwen2VLImageProcessor(**vision_kwargs),
        video_processor=Qwen3VLVideoProcessor(**vision_kwargs),
    )


def _qwen_config(
    model_type="qwen3_vl",
    architecture="Qwen3VLForConditionalGeneration",
    rope_parameters=MROPE,
    spatial_merge_size=2,
):
    return SimpleNamespace(
        architectures=[architecture],
        model_type=model_type,
        image_token_id=101,
        video_token_id=102,
        vision_start_token_id=104,
        vision_end_token_id=105,
        vision_config=SimpleNamespace(
            spatial_merge_size=spatial_merge_size,
            temporal_patch_size=2,
            tokens_per_second=25,
        ),
        text_config=SimpleNamespace(rope_parameters=rope_parameters),
        to_dict=lambda: {"model_type": model_type},
    )


def _qwen_plan(min_pixels=65536, max_pixels=16777216, resample="aten_u8"):
    return {
        "image": {
            "family": "qwen_vl",
            "image_token_id": 101,
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "image_mean": [float(x) for x in OPENAI_CLIP_MEAN],
            "image_std": [float(x) for x in OPENAI_CLIP_STD],
            "resample": resample,
        },
        "decode_needs_media": True,
    }


def _glm_hf_processor(**image_kwargs):
    geometry = {
        "patch_size": 14,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "patch_expand_factor": 1,
        "min_image_tokens": 16,
        "max_image_tokens": 8000,
    }
    geometry.update(image_kwargs)
    return Glm5NextProcessor(
        image_processor=Glm5NextImageProcessor(**geometry),
        tokenizer=_tokenizer(GLM_TOKENS, "<|endoftext|>"),
        video_processor=Glm5NextVideoProcessor(),
    )


def _glm_config(
    model_type="glm5_next",
    architecture="Glm5NextForConditionalGeneration",
    patch_size=14,
):
    return SimpleNamespace(
        architectures=[architecture],
        model_type=model_type,
        image_token_id=201,
        video_token_id=202,
        image_start_token_id=203,
        image_end_token_id=204,
        video_start_token_id=205,
        video_end_token_id=206,
        vision_config=SimpleNamespace(
            patch_size=patch_size, spatial_merge_size=2, temporal_patch_size=2
        ),
        text_config=SimpleNamespace(rope_parameters=None, qk_rope_head_dim=0),
        to_dict=lambda: {"model_type": model_type},
    )


def _glm_plan(**geometry):
    image = {
        "family": "glm5_next",
        "image_token_id": 201,
        "video_token_id": 202,
        "patch_size": 14,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "patch_expand_factor": 1,
        "min_image_tokens": 16,
        "max_image_tokens": 8000,
    }
    image.update(geometry)
    return {"image": image, "decode_needs_media": False}


def _patched_preprocess(self, images, *args, **kwargs):
    raise AssertionError("not run")


class _MediaPlanTestCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.publish()

    def publish(self, **overrides):
        reset_context()
        kwargs = dict(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            mm_processor_worker_num=1,
        )
        kwargs.update(overrides)
        server_args = ServerArgs(**kwargs)
        publish(server_args, role="test")
        self.server_args = server_args

    def build(self, processor_class, config, hf_processor):
        processor = processor_class(config, self.server_args, hf_processor, None)
        self.addCleanup(processor.shutdown)
        return processor


class TestQwenMediaPlan(_MediaPlanTestCase):
    def plans(self, config=None, hf_processor=None):
        config = config or _qwen_config()
        hf_processor = hf_processor or _qwen_hf_processor()
        return [
            self.build(processor_class, config, hf_processor).media_plan()
            for processor_class in (QwenVLImageProcessor, QwenTokenSpaceProcessor)
        ]

    def test_validated_model_types_publish_one_plan_on_both_routes(self):
        for model_type, architecture in (
            ("qwen2_5_vl", "Qwen2_5_VLForConditionalGeneration"),
            ("qwen3_vl", "Qwen3VLForConditionalGeneration"),
            ("qwen3_vl_moe", "Qwen3VLMoeForConditionalGeneration"),
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
            ("qwen4_exp", "Qwen4ExpForConditionalGeneration"),
        ):
            with self.subTest(model_type=model_type):
                config = _qwen_config(model_type, architecture)
                self.assertEqual(self.plans(config), [_qwen_plan()] * 2)

    def test_model_types_without_parity_evidence_publish_none(self):
        for model_type, architecture in (
            ("qwen2_vl", "Qwen2VLForConditionalGeneration"),
            ("intern_s2_preview", "InternS2PreviewForConditionalGeneration"),
            ("cosmos3_omni", "Cosmos3ForConditionalGeneration"),
        ):
            with self.subTest(model_type=model_type):
                config = _qwen_config(model_type, architecture)
                self.assertIsNone(
                    self.build(
                        QwenVLImageProcessor, config, _qwen_hf_processor()
                    ).media_plan()
                )

    def test_pixel_limit_overrides_are_published_where_caller_ids_are_kept(self):
        self.publish(mm_process_config={"image": {"max_pixels": 1003520}})
        plan = _qwen_plan(max_pixels=1003520)
        self.assertEqual(self.plans(), [plan, plan])
        config = _qwen_config("qwen3_5", "Qwen3_5ForConditionalGeneration")
        self.assertEqual(self.plans(config), [None, plan])

    def test_legacy_retokenizing_path_publishes_none(self):
        qwen3_5 = _qwen_config("qwen3_5", "Qwen3_5ForConditionalGeneration")
        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(False):
            self.assertEqual(self.plans(qwen3_5), [None, _qwen_plan()])
            self.assertEqual(self.plans(), [_qwen_plan()] * 2)
        with patch.object(Qwen3VLProcessor, "_get_num_multimodal_tokens", None):
            self.assertEqual(self.plans(qwen3_5), [None, _qwen_plan()])

    def test_other_image_options_publish_none(self):
        for image_config in (
            {"do_resize": False},
            {"size": {"shortest_edge": 65536, "longest_edge": 1003520}},
            {"max_pixels": 1003520, "patch_size": 14},
        ):
            with self.subTest(image_config=image_config):
                self.publish(mm_process_config={"image": image_config})
                self.assertEqual(self.plans(), [None, None])

    def test_non_mirrored_processor_settings_publish_none(self):
        for image_processor in (
            Qwen2VLImageProcessor(patch_size=16, do_normalize=False),
            Qwen2VLImageProcessor(patch_size=16, rescale_factor=1 / 127.5),
        ):
            with self.subTest(image_processor=image_processor.to_dict()):
                hf_processor = _qwen_hf_processor(image_processor)
                self.assertEqual(self.plans(hf_processor=hf_processor), [None, None])

    def test_exact_gpu_copy_publishes_the_hf_plan(self):
        hf_processor = with_exact_gpu_image_preprocess(_qwen_hf_processor())
        self.assertNotEqual(
            type(hf_processor.image_processor).__name__, "Qwen2VLImageProcessor"
        )
        self.assertEqual(self.plans(hf_processor=hf_processor), [_qwen_plan()] * 2)

    def test_patched_preprocess_publishes_none(self):
        with patch.object(Qwen2VLImageProcessor, "_preprocess", _patched_preprocess):
            self.assertEqual(self.plans(), [None, None])

    def test_merge_size_mismatch_publishes_none(self):
        config = _qwen_config(spatial_merge_size=4)
        self.assertEqual(self.plans(config), [None, None])

    def test_decode_needs_media_follows_mrope(self):
        config = _qwen_config(rope_parameters={"rope_theta": 5000000.0})
        for plan in self.plans(config):
            self.assertIs(plan["decode_needs_media"], False)

    def test_media_loading_gates_publish_none(self):
        for processor_class in (QwenVLImageProcessor, QwenTokenSpaceProcessor):
            with self.subTest(processor_class=processor_class.__name__):
                processor = self.build(
                    processor_class, _qwen_config(), _qwen_hf_processor()
                )
                loader = getattr(processor, "_core", processor)
                with patch.object(type(loader), "apply_exif_orientation", False):
                    self.assertIsNone(processor.media_plan())
                with patch.object(type(loader), "gpu_image_decode", "nvjpeg_fancy"):
                    self.assertIsNone(processor.media_plan())
                self.assertEqual(processor.media_plan(), _qwen_plan())

    def test_transformers_backend_publishes_none(self):
        processor = self.build(
            QwenVLImageProcessor, _qwen_config(), _qwen_hf_processor()
        )
        self.publish(model_impl="transformers")
        self.assertIsNone(processor.media_plan())

    def test_subclasses_publish_none(self):
        class Override(QwenVLImageProcessor):
            pass

        class OverrideStrategy(QwenTokenSpaceProcessStrategy):
            pass

        self.assertIsNone(
            self.build(Override, _qwen_config(), _qwen_hf_processor()).media_plan()
        )
        override_route = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            OverrideStrategy, QwenTokenSpaceServingSpec
        )
        self.assertIsNone(
            self.build(
                override_route, _qwen_config(), _qwen_hf_processor()
            ).media_plan()
        )


class TestGlm5NextMediaPlan(_MediaPlanTestCase):
    def plan(self, config=None, hf_processor=None):
        return self.build(
            Glm4vImageProcessor,
            config or _glm_config(),
            hf_processor or _glm_hf_processor(),
        ).media_plan()

    def test_publishes_the_metadata_spec(self):
        self.assertEqual(self.plan(), _glm_plan())

    def test_patch_expand_factor_publishes_none(self):
        hf_processor = _glm_hf_processor(patch_expand_factor=2)
        self.assertIsNone(self.plan(hf_processor=hf_processor))

    def test_image_options_publish_none(self):
        for image_config in (
            {"max_image_tokens": 1024},
            {"do_resize": False},
            {"patch_expand_factor": 2},
        ):
            with self.subTest(image_config=image_config):
                self.publish(mm_process_config={"image": image_config})
                self.assertIsNone(self.plan())

    def test_older_glm_models_publish_none(self):
        config = _glm_config("glm4v", "Glm4vForConditionalGeneration")
        self.assertIsNone(self.plan(config))

    def test_vision_config_disagreement_publishes_none(self):
        self.assertIsNone(self.plan(_glm_config(patch_size=16)))

    def test_exact_gpu_copy_publishes_the_hf_plan(self):
        hf_processor = with_exact_gpu_image_preprocess(_glm_hf_processor())
        self.assertIsNot(
            type(hf_processor.image_processor), Glm5NextImageProcessor
        )
        self.assertEqual(self.plan(hf_processor=hf_processor), _glm_plan())

    def test_resize_off_publishes_none(self):
        hf_processor = _glm_hf_processor()
        hf_processor = copy.copy(hf_processor)
        hf_processor.image_processor = copy.copy(hf_processor.image_processor)
        hf_processor.image_processor.do_resize = False
        self.assertIsNone(self.plan(hf_processor=hf_processor))


if __name__ == "__main__":
    unittest.main()
