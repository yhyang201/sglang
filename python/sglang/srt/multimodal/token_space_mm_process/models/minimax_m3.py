from types import MappingProxyType
from typing import Any

import msgspec
import torch

from sglang.srt.multimodal.minimax_m3_media_processing import (
    image_size_for_request,
    resize_images_for_request,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
    resolve_hf_image_kwargs,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)

_MINIMAX_M3_MODELS = ("MiniMaxM3SparseForConditionalGeneration",)

IMAGE_TOKEN = "]<]image[>["
VIDEO_TOKEN = "]<]video[>["
IMAGE_START_TOKEN = "]<]start of image[>["
IMAGE_END_TOKEN = "]<]end of image[>["


class LoadedImage(msgspec.Struct, frozen=True):
    image: Any
    source: Any


def size_image(image, source, *, image_processor, max_pixels):
    return resize_images_for_request(
        [image], [source], image_processor=image_processor, max_pixels=max_pixels
    )[0]


def _token_id(tokenizer, token):
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise ValueError(f"MiniMax-M3 tokenizer has no token {token!r}")
    return token_id


def _declares_mrope(hf_config):
    text_config = hf_config.text_config
    if not isinstance(text_config, dict):
        text_config = text_config.to_dict()
    rope = text_config.get("rope_parameters") or text_config.get("rope_scaling")
    return rope is not None and "mrope_section" in rope


class MiniMaxM3TokenSpaceServingSpec(TokenSpaceServingSpec):
    models = _MINIMAX_M3_MODELS
    pixel_values_in_model_dtype = True

    def build_mm_tokens(self, processor):
        from sglang.srt.multimodal.processors.base_processor import (
            MultimodalSpecialTokens,
        )

        return MultimodalSpecialTokens(
            image_token=IMAGE_TOKEN,
            image_token_id=_token_id(processor.tokenizer, IMAGE_TOKEN),
        ).build(processor)


class MiniMaxM3TokenSpaceProcessStrategy(TokenSpaceProcessStrategy):
    models = _MINIMAX_M3_MODELS
    mm_item_fields = MappingProxyType(
        {"pixel_values": Modality.IMAGE, "image_grid_thw": Modality.IMAGE}
    )
    mm_feature_fields = frozenset({"pixel_values"})
    gpu_image_decode = False

    def __init__(self, hf_config, processor, *, mm_process_config=None):
        super().__init__(hf_config, processor, mm_process_config=mm_process_config)
        tokenizer = processor.tokenizer
        image_token_id = _token_id(tokenizer, IMAGE_TOKEN)
        start_token_id = _token_id(tokenizer, IMAGE_START_TOKEN)
        end_token_id = _token_id(tokenizer, IMAGE_END_TOKEN)
        wrapped = IMAGE_START_TOKEN + IMAGE_TOKEN * 2 + IMAGE_END_TOKEN
        if tokenizer.encode(wrapped, add_special_tokens=False) != [
            start_token_id,
            image_token_id,
            image_token_id,
            end_token_id,
        ]:
            raise ValueError(
                "MiniMax-M3 tokenizer does not encode the image markers as single tokens"
            )
        self.mm_token_expansion_params = {
            "image_token_id": image_token_id,
            "video_token_id": _token_id(tokenizer, VIDEO_TOKEN),
            "vision_start_token_id": start_token_id,
            "vision_end_token_id": end_token_id,
            "merge_size": processor.image_processor.merge_size,
        }
        self._declares_mrope = _declares_mrope(hf_config)

    def resolve_media_options(
        self, processor, *, image_device=None, video_device=None
    ) -> dict:
        return super().resolve_media_options(processor)

    def load_image(self, source):
        return LoadedImage(image=super().load_image(source), source=source)

    def load_video(self, source, *, video_decode_device):
        return source

    def process_image(self, image, processor, preprocess_kwargs, **kwargs):
        if self._declares_mrope:
            raise ValueError(
                "MiniMax-M3 token-space processing gives images no M-RoPE positions, "
                "but this checkpoint declares mrope_section"
            )
        image_processor = processor.image_processor
        sized = size_image(
            image.image,
            image.source,
            image_processor=image_processor,
            max_pixels=self.image_config.get("max_pixels"),
        )
        return dict(
            image_processor(
                images=[sized], return_tensors="pt", **{**kwargs, "do_resize": False}
            )
        )

    def plan_image(self, width, height, processor, **kwargs):
        if self._declares_mrope:
            return None
        image_processor = processor.image_processor
        resized_height, resized_width = image_size_for_request(
            width,
            height,
            image_processor=image_processor,
            max_pixels=self.image_config.get("max_pixels"),
        )
        patch_size = resolve_hf_image_kwargs(
            image_processor, {**kwargs, "do_resize": False}
        )["patch_size"]
        grid = [1, resized_height // patch_size, resized_width // patch_size]
        return self._plan_from_features(
            {"image_grid_thw": torch.tensor([grid], dtype=torch.long)},
            processor=processor,
        )

    def process_video(self, video, processor, preprocess_kwargs, **kwargs):
        raise ValueError(
            "MiniMax-M3 token-space processing does not support video input"
        )

    def get_mm_token_expansion_spec(self, media_features, *, encode_expansion_text):
        params = self.mm_token_expansion_params
        merge_length = params["merge_size"] ** 2
        return {
            params["image_token_id"]: [
                [params["vision_start_token_id"]]
                + [params["image_token_id"]] * (int(grid.prod()) // merge_length)
                + [params["vision_end_token_id"]]
                for grid in media_features.get("image_grid_thw", ())
            ]
        }
