from __future__ import annotations

import itertools
from array import array
from typing import TYPE_CHECKING, FrozenSet, Optional, Sequence

import numpy as np

from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.multimodal.processors.base_processor import (
        BaseMultimodalProcessor,
    )

MEDIA_ELIDED_IDENTITY_TAG = "sglang-pd-decode-media-elided-v1"


def media_placeholder_token_ids(
    mm_processor: Optional[BaseMultimodalProcessor],
) -> Optional[FrozenSet[int]]:
    if mm_processor is None or mm_processor.mm_tokens is None:
        return None
    mm_tokens = mm_processor.mm_tokens
    token_ids = set()
    for token, regex, token_id in (
        (mm_tokens.image_token, mm_tokens.image_token_regex, mm_tokens.image_token_id),
        (mm_tokens.video_token, mm_tokens.video_token_regex, mm_tokens.video_token_id),
        (mm_tokens.audio_token, mm_tokens.audio_token_regex, mm_tokens.audio_token_id),
    ):
        if token_id is None:
            if token is not None or regex is not None:
                return None
            continue
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            return None
        token_ids.add(int(token_id))
    return frozenset(token_ids) or None


def is_media_elided(
    *,
    input_ids: Sequence[int],
    has_media: bool,
    placeholder_token_ids: Optional[FrozenSet[int]],
) -> bool:
    if has_media:
        return False
    if placeholder_token_ids is None:
        return True
    ids = (
        np.frombuffer(input_ids, dtype=np.int64)
        if isinstance(input_ids, array) and input_ids.typecode == "q"
        else np.asarray(input_ids, dtype=np.int64)
    )
    if ids.size == 0:
        return False
    if int(ids.max()) >= MM_PAD_SHIFT_VALUE:
        return True
    placeholders = np.fromiter(placeholder_token_ids, dtype=np.int64)
    return bool(np.isin(ids, placeholders).any())


class DecodeMediaElisionGuard:
    def __init__(self, *, placeholder_token_ids: Optional[FrozenSet[int]]):
        self.placeholder_token_ids = placeholder_token_ids
        self._elided_count = itertools.count()

    @classmethod
    def from_processor(
        cls, mm_processor: Optional[BaseMultimodalProcessor]
    ) -> DecodeMediaElisionGuard:
        return cls(placeholder_token_ids=media_placeholder_token_ids(mm_processor))

    def bind(self, req: Req) -> None:
        mm_inputs = req.multimodal_inputs
        has_media = mm_inputs is not None and bool(mm_inputs.mm_items)
        if not is_media_elided(
            input_ids=req.origin_input_ids,
            has_media=has_media,
            placeholder_token_ids=self.placeholder_token_ids,
        ):
            return
        req.mark_media_elided(
            (MEDIA_ELIDED_IDENTITY_TAG, req.filler_seed, next(self._elided_count))
        )
