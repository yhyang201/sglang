# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""HF processor classes live in sglang.srt.configs.minimax_vl_processor to avoid circular imports with model classes."""

import itertools
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.srt.multimodal.minimax_m3_media_processing import (
    DEFAULT_IMAGE_LONG_SIDE as DEFAULT_IMAGE_LONG_SIDE,
)
from sglang.srt.multimodal.minimax_m3_media_processing import (
    _check_max_long_side_pixel,
    _check_video_fps,
)
from sglang.srt.multimodal.minimax_m3_media_processing import (
    _compute_sampled_frame_indices as _compute_sampled_frame_indices,
)
from sglang.srt.multimodal.minimax_m3_media_processing import (
    _max_long_side_pixel,
    _video_fps,
    resize_images_for_request,
    sample_video_frames,
    video_frame_timestamps,
    video_resize_config,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)


async def get_video_tensor(
    vr,
    image_factor: int,
    max_size: Tuple[int, int],
    fps: Optional[float] = None,
    frame_max_size: Optional[int] = None,
    max_frames: Optional[int] = None,
    resize_fn=None,
    max_long_side_pixel: Optional[int] = None,
) -> Tuple[torch.Tensor, dict]:
    return sample_video_frames(
        vr,
        image_factor=image_factor,
        max_size=max_size,
        fps=fps,
        frame_max_size=frame_max_size,
        max_frames=max_frames,
        resize_fn=resize_fn,
        max_long_side_pixel=max_long_side_pixel,
    )


def expand_media_tokens(
    ids: List[int], replacements: Dict[int, List[List[int]]], *, im_start_id: int
) -> List[int]:
    output = []
    consumed = dict.fromkeys(replacements, 0)
    pos = 0
    while pos < len(ids):
        # Already expanded media must match its processed grid exactly.
        for token, chunks in replacements.items():
            index = consumed[token]
            if (
                index < len(chunks)
                and ids[pos : pos + len(chunks[index])] == chunks[index]
            ):
                chunk = chunks[index]
                output.extend(chunk)
                consumed[token] += 1
                pos += len(chunk)
                break
        else:
            token = ids[pos]
            if token == im_start_id:
                raise ValueError(
                    "Expanded media tokens do not match the processed media"
                )
            if token in replacements:
                index = consumed[token]
                if index >= len(replacements[token]):
                    raise ValueError("More media placeholders than supplied media")
                output.extend(replacements[token][index])
                consumed[token] += 1
                pos += 1
                continue
            output.append(token)
            pos += 1
    if any(consumed[token] != len(chunks) for token, chunks in replacements.items()):
        raise ValueError("Supplied media is missing a matching placeholder")
    return output


def preprocess_for_encoder(
    items: list, modality: Modality, *, processor, mm_process_config: dict
) -> dict:
    if modality == Modality.IMAGE:
        return _preprocess_images_for_encoder(
            items, processor=processor, image_config=mm_process_config.get("image", {})
        )
    if modality == Modality.VIDEO:
        return _preprocess_videos_for_encoder(
            items, processor=processor, video_config=mm_process_config.get("video", {})
        )
    raise ValueError(f"MiniMax-M3 does not accept {modality.name.lower()} input")


def _preprocess_images_for_encoder(items: list, *, processor, image_config: dict):
    images = [item["image"] if isinstance(item, dict) else item for item in items]
    resized = resize_images_for_request(
        images,
        items,
        image_processor=processor.image_processor,
        max_pixels=image_config.get("max_pixels"),
    )
    return processor.image_processor(
        images=resized, return_tensors="pt", **{**image_config, "do_resize": False}
    )


def _preprocess_videos_for_encoder(items: list, *, processor, video_config: dict):
    video_config = dict(video_config)
    default_fps = video_config.pop("fps", None)
    frame_max_size = video_config.pop("frame_max_size", None)
    max_frames = video_config.pop("max_frames", None)
    video_processor = processor.video_processor
    image_factor, max_size = video_resize_config(video_processor)
    videos, metadata = [], []
    for item in items:
        fps = _check_video_fps(_video_fps(item))
        frames, frame_metadata = sample_video_frames(
            item["video"] if isinstance(item, dict) else item,
            image_factor=image_factor,
            max_size=max_size,
            fps=default_fps if fps is None else fps,
            frame_max_size=frame_max_size,
            max_frames=max_frames,
            resize_fn=getattr(video_processor, "resize_frames", None),
            max_long_side_pixel=_check_max_long_side_pixel(
                _max_long_side_pixel(item), image_factor
            ),
        )
        videos.append(frames)
        metadata.append(frame_metadata)
    result = video_processor(
        videos=videos, return_tensors="pt", **{"do_resize": False, **video_config}
    )
    result["video_timestamps"] = [
        video_frame_timestamps(
            frame_metadata, int(grid[0]), video_processor.temporal_patch_size
        )
        for frame_metadata, grid in zip(metadata, result["video_grid_thw"])
    ]
    return result


def _media_token_runs(input_ids: List[int], token_id: int) -> List[Tuple[int, int]]:
    runs = []
    start = None
    for pos, token in enumerate(input_ids + [None]):
        if token == token_id and start is None:
            start = pos
        elif token != token_id and start is not None:
            runs.append((start, pos - 1))
            start = None
    return runs


class MiniMaxM3VLProcessor(BaseMultimodalProcessor):
    pixel_values_in_model_dtype = True
    models = [MiniMaxM3SparseForConditionalGeneration]

    gpu_image_decode = False
    # The tokenizer process shares GPU 0 with the scheduler; long videos
    # preprocessed there run it out of memory.
    video_preprocessing_device = "cpu"

    # M3's tokenizer has no pad_token.
    tokenizer_padding = False

    IMAGE_TOKEN = "]<]image[>["
    VIDEO_TOKEN = "]<]video[>["
    IMAGE_START_TOKEN = "]<]start of image[>["
    IMAGE_END_TOKEN = "]<]end of image[>["

    @staticmethod
    def _token_id(tokenizer, token):
        token_id = tokenizer.convert_tokens_to_ids(token)
        assert token_id is not None, f"token id for {token!r} not found"
        return token_id

    @property
    def spatial_merge_size(self):
        return self._processor.image_processor.merge_size

    def _video_resize_config(self):
        return video_resize_config(self._processor.video_processor)

    def _resize_images_for_request(self, images: list, image_data: list) -> list:
        return resize_images_for_request(
            images,
            image_data,
            image_processor=self._processor.image_processor,
            max_pixels=self.image_config.get("max_pixels"),
        )

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        tokenizer = _processor.tokenizer
        assert tokenizer is not None, "tokenizer is required"

        self.IM_TOKEN_ID = self._token_id(tokenizer, self.IMAGE_TOKEN)
        self.VIDEO_TOKEN_ID = self._token_id(tokenizer, self.VIDEO_TOKEN)
        self.IM_START_TOKEN_ID = self._token_id(tokenizer, self.IMAGE_START_TOKEN)
        self.IM_END_TOKEN_ID = self._token_id(tokenizer, self.IMAGE_END_TOKEN)
        self.video_fps = self.video_config.pop("fps", None)
        self.video_frame_max_size = self.video_config.pop("frame_max_size", None)
        self.video_max_frames = self.video_config.pop("max_frames", None)

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.IMAGE_TOKEN,
            image_token_id=self.IM_TOKEN_ID,
            video_token=self.VIDEO_TOKEN,
            video_token_id=self.VIDEO_TOKEN_ID,
        ).build(_processor)

    preserve_processor_input_ids = True

    @cached_property
    def feature_dtype(self) -> torch.dtype:
        return model_config_of(self.server_args).dtype

    def _postprocess_mm_items_before_transport(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        images: Optional[List[Any]],
    ) -> List[MultimodalDataItem]:
        for item in mm_items:
            if (
                isinstance(item.feature, torch.Tensor)
                and item.feature.is_floating_point()
            ):
                item.feature = item.feature.to(self.feature_dtype)
        return mm_items

    def process_mm_data(
        self,
        input_text,
        images=None,
        videos=None,
        audios=None,
        input_ids=None,
        video_metadata=None,
        images_resized=False,
        processor=None,
        **kwargs,
    ):
        processor, _ = self._resolve_processor(processor)
        image_config = (
            {**self.image_config, "do_resize": False}
            if images_resized
            else self.image_config
        )
        if input_ids is None:
            if images_resized:
                kwargs["images_kwargs"] = {"do_resize": False}
            return super().process_mm_data(
                input_text=input_text,
                images=images,
                videos=videos,
                audios=audios,
                processor=processor,
                video_metadata=video_metadata,
                **kwargs,
            )
        # Tokenized prompts must retain every text token. Decoding and encoding
        # the entire prompt can change BPE boundaries and special-token IDs.
        result = {}
        if images:
            result.update(
                processor.image_processor(
                    images=images, return_tensors="pt", **image_config
                )
            )
        if videos:
            result.update(
                processor.video_processor(
                    videos=videos,
                    return_tensors="pt",
                    **{"do_resize": False, **self.video_config},
                )
            )
            if video_metadata is not None:
                from types import SimpleNamespace

                result["video_metadata"] = [
                    SimpleNamespace(**m) if isinstance(m, dict) else m
                    for m in video_metadata
                ]
        ids = torch.as_tensor(input_ids, dtype=torch.long).flatten().tolist()
        image_grids = result.get("image_grid_thw")
        video_grids = result.get("video_grid_thw")
        video_timestamps = [
            (
                None
                if metadata is None
                else video_frame_timestamps(
                    vars(metadata),
                    int(grid[0]),
                    processor.video_processor.temporal_patch_size,
                )
            )
            for grid, metadata in zip(
                [] if video_grids is None else video_grids,
                result.get("video_metadata") or itertools.repeat(None),
            )
        ]
        # Checkpoint processors may define their own __call__ without the optional
        # replace_image_token/replace_video_token hooks, so build the text here.
        replacements = {
            self.IM_TOKEN_ID: [
                self._encode_media_text(self._image_placeholder_text(grid))
                for grid in ([] if image_grids is None else image_grids)
            ],
            self.VIDEO_TOKEN_ID: [
                self._encode_media_text(self._video_placeholder_text(grid, timestamps))
                for grid, timestamps in zip(
                    [] if video_grids is None else video_grids, video_timestamps
                )
            ],
        }
        output = expand_media_tokens(
            ids, replacements, im_start_id=self.IM_START_TOKEN_ID
        )
        result["input_ids"] = torch.tensor([output], dtype=torch.long)
        result["attention_mask"] = torch.ones_like(result["input_ids"])
        return result

    async def process_mm_data_async(
        self,
        image_data: Optional[list],
        audio_data: Optional[list],
        input_text: str | list[int],
        request_obj,
        **kwargs,
    ) -> dict:
        video_data = request_obj.video_data
        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=video_data,
            multimodal_tokens=self.mm_tokens,
        )

        images_resized = False
        # Precomputed inputs keep their own processing unless they ask for a resize.
        if base_output.images and (
            all(isinstance(image, Image.Image) for image in base_output.images)
            or any(_max_long_side_pixel(item) is not None for item in image_data or [])
        ):
            base_output.images = self._resize_images_for_request(
                base_output.images, image_data
            )
            images_resized = True

        video_metadata = None
        if base_output.videos:
            image_factor, max_size = self._video_resize_config()
            video_items = video_data or []
            if len(video_items) != len(base_output.videos):
                if any(
                    _video_fps(item) is not None
                    or _max_long_side_pixel(item) is not None
                    for item in video_items
                ):
                    raise ValueError(
                        f"per-video options need one loaded video per video item, "
                        f"got {len(base_output.videos)} videos for "
                        f"{len(video_items)} items"
                    )
                video_items = [None] * len(base_output.videos)
            videos_processed = []
            for video, item in zip(base_output.videos, video_items):
                fps = _check_video_fps(_video_fps(item))
                videos_processed.append(
                    await get_video_tensor(
                        video,
                        image_factor=image_factor,
                        max_size=max_size,
                        fps=self.video_fps if fps is None else fps,
                        frame_max_size=self.video_frame_max_size,
                        max_frames=self.video_max_frames,
                        resize_fn=getattr(
                            self._processor.video_processor, "resize_frames", None
                        ),
                        max_long_side_pixel=_check_max_long_side_pixel(
                            _max_long_side_pixel(item), image_factor
                        ),
                    )
                )
            base_output.videos, video_metadata = map(list, zip(*videos_processed))

        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
            base_output=base_output,
            mm_tokens=self.mm_tokens,
            video_metadata=video_metadata,
            **({"images_resized": True} if images_resized else {}),
            **({"input_ids": input_text} if isinstance(input_text, list) else {}),
        )

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids,
            mm_items=mm_items,
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
            im_token_id=self.IM_TOKEN_ID,
            video_token_id=self.VIDEO_TOKEN_ID,
        )

    def get_mm_data(self, prompt, embeddings, **kwargs):
        image_grids = kwargs.get("img_grid_thw")
        video_grids = kwargs.get("video_grid_thw")
        replacements = {
            self.IM_TOKEN_ID: [
                self._encode_media_text(self._image_placeholder_text(grid))
                for grid in ([] if image_grids is None else image_grids)
            ],
            self.VIDEO_TOKEN_ID: [
                self._encode_media_text(self._video_placeholder_text(grid, timestamps))
                for grid, timestamps in zip(
                    [] if video_grids is None else video_grids,
                    kwargs.get("video_timestamps") or itertools.repeat(None),
                )
            ],
        }
        ids = (
            list(prompt)
            if isinstance(prompt, list)
            else self._tokenizer.encode(prompt, add_special_tokens=False)
        )
        input_ids = expand_media_tokens(
            ids, replacements, im_start_id=self.IM_START_TOKEN_ID
        )
        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=self._precomputed_media_items(
                input_ids=input_ids,
                embeddings=embeddings,
                frames_per_video=(
                    [] if video_grids is None else [int(g[0]) for g in video_grids]
                ),
            ),
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
            im_token_id=self.IM_TOKEN_ID,
            video_token_id=self.VIDEO_TOKEN_ID,
        )

    def _encode_media_text(self, text: str) -> List[int]:
        return self._processor.tokenizer.encode(text, add_special_tokens=False)

    def _image_placeholder_text(self, grid) -> str:
        merge_size = self._processor.image_processor.merge_size
        return (
            self.IMAGE_START_TOKEN
            + self.IMAGE_TOKEN * (int(grid[0] * grid[1] * grid[2]) // merge_size**2)
            + self.IMAGE_END_TOKEN
        )

    def _video_placeholder_text(self, grid, timestamps: Optional[List[float]]) -> str:
        merge_size = self._processor.video_processor.merge_size
        frame = (
            self.IMAGE_START_TOKEN
            + self.VIDEO_TOKEN * (int(grid[1] * grid[2]) // merge_size**2)
            + self.IMAGE_END_TOKEN
        )
        if timestamps is None:
            return frame * int(grid[0])
        return "".join(f"]<]{ts:.1f} seconds[>[" + frame for ts in timestamps)

    def _precomputed_media_items(
        self, *, input_ids: List[int], embeddings: dict, frames_per_video: List[int]
    ) -> List[MultimodalDataItem]:
        image_runs = _media_token_runs(input_ids, self.IM_TOKEN_ID)
        runs_per_item = {
            Modality.IMAGE: (image_runs, [1] * len(image_runs)),
            Modality.VIDEO: (
                _media_token_runs(input_ids, self.VIDEO_TOKEN_ID),
                frames_per_video,
            ),
        }
        items = []
        for modality, (runs, item_run_counts) in runs_per_item.items():
            run_start = row_start = 0
            for run_count in item_run_counts:
                offsets = runs[run_start : run_start + run_count]
                num_rows = sum(end - start + 1 for start, end in offsets)
                items.append(
                    MultimodalDataItem(
                        modality=modality,
                        offsets=offsets,
                        precomputed_embeddings=embeddings[modality][
                            row_start : row_start + num_rows
                        ],
                    )
                )
                run_start += run_count
                row_start += num_rows
        return items
