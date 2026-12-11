import re
from types import MappingProxyType

import msgspec
import torch
from transformers import BatchFeature

from sglang.srt.multimodal.cache.prefix_identity import (
    supports_causal_media_architectures,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)

_KIMI_K3_MODELS = (
    "KimiK3ForConditionalGeneration",
    "KimiK31ForConditionalGeneration",
)

IMAGE_TOKEN = "<|media_pad|>"
MEDIA_BEGIN_TOKEN = "<|media_begin|>"
MEDIA_CONTENT_TOKEN = "<|media_content|>"
MEDIA_END_TOKEN = "<|media_end|>"

_IMAGE_SIZES = "image_sizes"
_NUM_IMAGE_TOKENS = "num_image_tokens"


class _ImageSize(msgspec.Struct, frozen=True):
    size: tuple[int, int]


def _token_id(tokenizer, token):
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise ValueError(f"Kimi-K3 tokenizer has no token {token!r}")
    return token_id


class KimiK3TokenSpaceServingSpec(TokenSpaceServingSpec):
    models = _KIMI_K3_MODELS
    auto_mm_io_worker_num = 16
    uses_mrope_positions = False
    pixel_values_in_model_dtype = True

    def __init__(self, hf_config):
        super().__init__(hf_config)
        if supports_causal_media_architectures(hf_config.architectures):
            self.causal_media_prefix_modalities = frozenset((Modality.IMAGE,))

    def build_mm_tokens(self, processor):
        from sglang.srt.multimodal.processors.base_processor import (
            MultimodalSpecialTokens,
        )

        return MultimodalSpecialTokens(
            image_token=IMAGE_TOKEN,
            image_token_id=self.hf_config.media_placeholder_token_id,
            image_token_regex=re.compile(r"(?:<\|media_pad\|>)+"),
        ).build(processor)


class KimiK3TokenSpaceProcessStrategy(TokenSpaceProcessStrategy):
    models = _KIMI_K3_MODELS
    mm_item_fields = MappingProxyType(
        {"pixel_values": Modality.IMAGE, "image_grid_thw": Modality.IMAGE}
    )
    mm_feature_fields = frozenset({"pixel_values"})
    gpu_image_decode = False
    apply_exif_orientation = False
    discard_alpha_channel = False

    def __init__(self, hf_config, processor, *, mm_process_config=None):
        super().__init__(hf_config, processor, mm_process_config=mm_process_config)
        tokenizer = processor.tokenizer
        image_token_id = hf_config.media_placeholder_token_id
        if _token_id(tokenizer, IMAGE_TOKEN) != image_token_id:
            raise ValueError(
                f"Kimi-K3 media_placeholder_token_id {image_token_id} is not "
                f"the tokenizer's {IMAGE_TOKEN}"
            )
        self.mm_token_expansion_params = {
            "image_token_id": image_token_id,
            "media_begin_token_id": _token_id(tokenizer, MEDIA_BEGIN_TOKEN),
            "media_content_token_id": _token_id(tokenizer, MEDIA_CONTENT_TOKEN),
            "media_end_token_id": _token_id(tokenizer, MEDIA_END_TOKEN),
        }

    def resolve_media_options(
        self, processor, *, image_device=None, video_device=None
    ) -> dict:
        return super().resolve_media_options(processor)

    def load_video(self, source, *, video_decode_device):
        return source

    def load_audio(self, source):
        return source

    def process_image(self, image, processor, preprocess_kwargs, **kwargs):
        media_processor = processor.media_processor
        num_image_tokens = media_processor.media_tokens_calculator(
            {"type": "image", "image": image}
        )
        features = media_processor.preprocess(
            [{"type": "image", "image": image}], return_tensors="pt"
        )
        return {
            "pixel_values": features["pixel_values"],
            "image_grid_thw": features["grid_thws"],
            _IMAGE_SIZES: torch.tensor([image.size], dtype=torch.int64),
            _NUM_IMAGE_TOKENS: torch.tensor([num_image_tokens], dtype=torch.int64),
        }

    def plan_image(self, width, height, processor, **kwargs):
        media_processor = processor.media_processor
        resize = media_processor.get_resize_config(
            {"type": "image", "image": _ImageSize(size=(width, height))}
        )
        patch_size = media_processor.media_proc_cfg["patch_size"]
        grid = [
            1,
            (resize["new_height"] + resize["pad_height"]) // patch_size,
            (resize["new_width"] + resize["pad_width"]) // patch_size,
        ]
        return self._plan_from_features(
            {
                "image_grid_thw": torch.tensor([grid], dtype=torch.int64),
                _IMAGE_SIZES: torch.tensor([[width, height]], dtype=torch.int64),
                _NUM_IMAGE_TOKENS: torch.tensor(
                    [resize["num_tokens"]], dtype=torch.int64
                ),
            },
            processor=processor,
        )

    def process_video(self, video, processor, preprocess_kwargs, **kwargs):
        raise ValueError(
            "Kimi-K3 token-space processing supports image input only, not video"
        )

    def process_audio(self, audio, processor, preprocess_kwargs, **kwargs):
        raise ValueError(
            "Kimi-K3 token-space processing supports image input only, not audio"
        )

    def build_processor_output(
        self,
        media_features: BatchFeature,
        input_ids: list[int],
        *,
        processor,
    ) -> BatchFeature:
        output = super().build_processor_output(
            media_features, input_ids, processor=processor
        )
        output.pop(_IMAGE_SIZES, None)
        output.pop(_NUM_IMAGE_TOKENS, None)
        return output

    def get_mm_token_expansion_spec(self, media_features, *, encode_expansion_text):
        params = self.mm_token_expansion_params
        sizes = media_features.get(_IMAGE_SIZES)
        counts = media_features.get(_NUM_IMAGE_TOKENS)
        if sizes is None:
            return {params["image_token_id"]: []}
        return {
            params["image_token_id"]: [
                [
                    params["media_begin_token_id"],
                    *encode_expansion_text(f"image {width}x{height}"),
                    params["media_content_token_id"],
                ]
                + [params["image_token_id"]] * count
                + [params["media_end_token_id"]]
                for (width, height), count in zip(sizes.tolist(), counts.tolist())
            ]
        }
