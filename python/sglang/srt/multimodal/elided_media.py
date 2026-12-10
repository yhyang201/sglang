import os
from typing import List, Optional, Sequence

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.multimodal.token_space_mm_process.process_strategy import ImagePlan
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)

_IDENTITY_BYTES = 32


class ElidedImageRebuilder:
    def __init__(self, *, mm_processor, disaggregation_mode: DisaggregationMode):
        self._mm_processor = (
            mm_processor
            if disaggregation_mode == DisaggregationMode.DECODE
            and isinstance(mm_processor, TokenSpaceSGLangProcessor)
            and mm_processor.plans_images
            else None
        )

    def rebuild(
        self,
        *,
        input_ids: Optional[Sequence[int]],
        image_sizes: List[List[int]],
    ) -> MultimodalProcessorOutput:
        if self._mm_processor is None:
            raise ValueError(
                "image_sizes stands for images elided from a PD decode request, "
                "and only a decode engine serving its model with "
                "--enable-token-space-processor and a strategy that plans images "
                "by size can rebuild them; send the images instead."
            )
        if input_ids is None:
            raise ValueError("image_sizes needs input_ids that hold the images.")
        if not image_sizes:
            raise ValueError("image_sizes lists no image.")
        image_plans = self._mm_processor.plan_images(image_sizes)
        _check_expansions(input_ids=input_ids, image_plans=image_plans)
        return self._mm_processor.planned_image_output(
            input_ids=input_ids,
            image_plans=image_plans,
            identities=[os.urandom(_IDENTITY_BYTES) for _ in image_plans],
        )


def _check_expansions(
    *, input_ids: Sequence[int], image_plans: List[ImagePlan]
) -> None:
    ids = list(input_ids)
    image_token_id = image_plans[0].image_token_id
    positions = (
        (torch.as_tensor(ids, dtype=torch.long) == image_token_id)
        .nonzero()
        .squeeze(1)
        .tolist()
    )
    used = 0
    end = 0
    for index, plan in enumerate(image_plans):
        left = len(positions) - used
        if plan.num_tokens > left:
            raise ValueError(
                f"image {index} expands to {plan.num_tokens} image tokens, but "
                f"input_ids hold {left} more."
            )
        start = positions[used] - plan.expansion.index(image_token_id)
        if start < end or tuple(ids[start : start + len(plan.expansion)]) != (
            plan.expansion
        ):
            raise ValueError(
                f"input_ids do not hold the expansion of image {index} where its "
                "image tokens start."
            )
        used += plan.num_tokens
        end = start + len(plan.expansion)
    if used < len(positions):
        raise ValueError(
            f"input_ids hold {len(positions) - used} image tokens after the last "
            f"of the {len(image_plans)} image(s) in image_sizes."
        )
