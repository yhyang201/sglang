from typing import Any, Dict, Optional

from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.multimodal import exact_gpu_image_preprocess
from sglang.srt.multimodal.exact_gpu_image_preprocess import hf_image_processor_class
from sglang.srt.runtime_context import get_model

QWEN_VL_MEDIA_PLAN_MODEL_TYPES = frozenset(
    (
        "qwen2_5_vl",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
    )
)

GLM5_NEXT_IMAGE_PROCESSORS = frozenset(
    ("Glm5NextImageProcessor", "Glm5NextImageProcessorPil")
)

GLM5_NEXT_GEOMETRY = (
    "patch_size",
    "merge_size",
    "temporal_patch_size",
    "patch_expand_factor",
    "min_image_tokens",
    "max_image_tokens",
)

def decode_needs_media(hf_config) -> bool:
    text_config = getattr(hf_config, "text_config", None) or hf_config
    _, rope_parameters = get_rope_config(text_config)
    return rope_parameters is not None and "mrope_section" in rope_parameters


def media_loading_matches_plan(processor) -> bool:
    return (
        processor.apply_exif_orientation is True
        and processor.gpu_image_decode in (True, False)
        and str(get_model().model_impl).lower() in ("auto", "sglang")
    )


def expands_caller_input_ids(processor) -> bool:
    return (
        envs.SGLANG_MM_AVOID_RETOKENIZE.get()
        and not processor.preserve_processor_input_ids
        and not processor.image_config
        and callable(getattr(processor._processor, "_get_num_multimodal_tokens", None))
    )


def _runs_hf_geometry(image_processor) -> bool:
    hf_class = hf_image_processor_class(image_processor)
    hf_preprocess_module = hf_class._preprocess.__module__
    return (
        hf_class.__module__.startswith("transformers.")
        and hf_preprocess_module.startswith("transformers.")
        and type(image_processor)._preprocess.__module__
        in (hf_preprocess_module, exact_gpu_image_preprocess.__name__)
    )


def _all_int(values) -> bool:
    return all(type(value) is int for value in values)


def qwen_vl_media_plan(
    *,
    processor,
    hf_config,
    image_token_id: int,
    spatial_merge_size: int,
    image_config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    from sglang.srt.rust_server.multimodal import (
        resolve_image_fields,
        rust_mm_family_named,
    )

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None or not _runs_hf_geometry(image_processor):
        return None
    resample = rust_mm_family_named("qwen_vl").image_processors.get(
        hf_image_processor_class(image_processor).__name__
    )
    if resample is None:
        return None
    fields = resolve_image_fields(
        image_processor,
        hf_config=hf_config,
        resample=resample,
        image_overrides=dict(image_config or {}),
    )
    if fields is None:
        return None
    image = {
        "family": "qwen_vl",
        **fields,
        "image_mean": list(fields["image_mean"]),
        "image_std": list(fields["image_std"]),
    }
    integers = (
        "image_token_id",
        "patch_size",
        "merge_size",
        "temporal_patch_size",
        "min_pixels",
        "max_pixels",
    )
    if (
        not _all_int([image[key] for key in integers])
        or len(image["image_mean"]) != 3
        or len(image["image_std"]) != 3
        or image["image_token_id"] != image_token_id
        or image["merge_size"] != spatial_merge_size
        or getattr(processor, "image_token_id", image_token_id) != image_token_id
    ):
        return None
    return {"image": image, "decode_needs_media": decode_needs_media(hf_config)}


def glm5_next_media_plan(
    *,
    processor,
    hf_config,
    image_token_id: int,
) -> Optional[Dict[str, Any]]:
    image_processor = getattr(processor, "image_processor", None)
    if (
        image_processor is None
        or not _runs_hf_geometry(image_processor)
        or hf_image_processor_class(image_processor).__name__
        not in GLM5_NEXT_IMAGE_PROCESSORS
    ):
        return None
    if (
        getattr(image_processor, "do_resize", None) is not True
        or getattr(image_processor, "do_center_crop", None)
        or getattr(image_processor, "do_pad", None)
    ):
        return None
    vision_config = hf_config.vision_config
    declared = (
        vision_config.patch_size,
        vision_config.spatial_merge_size,
        vision_config.temporal_patch_size,
    )
    image = {
        "family": "glm5_next",
        "image_token_id": image_token_id,
        "video_token_id": hf_config.video_token_id,
        **{name: getattr(image_processor, name, None) for name in GLM5_NEXT_GEOMETRY},
    }
    planned = (image["patch_size"], image["merge_size"], image["temporal_patch_size"])
    if (
        not _all_int([value for key, value in image.items() if key != "family"])
        or declared != planned
        or hf_config.image_token_id != image_token_id
        or getattr(processor, "image_token_id", image_token_id) != image_token_id
    ):
        return None
    return {"image": image, "decode_needs_media": decode_needs_media(hf_config)}
