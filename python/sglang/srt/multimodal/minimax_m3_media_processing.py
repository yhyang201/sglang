import math
from typing import Any, List, Optional, Tuple

import torch
import torchvision
import torchvision.transforms.v2.functional as tvF
from PIL import Image
from torchvision.transforms import InterpolationMode

from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.qwen_vl_media_processing import smart_resize

# Per-request media limits; requests outside them are rejected with HTTP 400.
MAX_IMAGE_PIXELS = 12845056
MAX_VIDEO_PIXELS = 301056000
MIN_VIDEO_FPS = 0.2
MAX_VIDEO_FPS = 5.0
# Per the MiniMax-M3 size spec; an image without max_long_side_pixel uses the default.
MIN_SHORT_SIDE = 112
MIN_LONG_SIDE_PIXEL = 112
MAX_LONG_SIDE_PIXEL = 3584
MAX_ASPECT_RATIO = 200
DEFAULT_IMAGE_LONG_SIDE = 2016


def _compute_aligned_size(
    height: int, width: int, factor: int, max_long_side_pixel: int
) -> Tuple[int, int]:
    # Returns (height, width): shrink the long side to the cap (max_long_side_pixel
    # rounded down to factor), else enlarge a short side below MIN_SHORT_SIDE;
    # the cap wins when an extreme aspect ratio cannot satisfy both.
    ratio = max(height, width) / min(height, width)
    if ratio > MAX_ASPECT_RATIO:
        raise ValueError(
            f"media aspect ratio must be <= {MAX_ASPECT_RATIO}, got {ratio:.1f}"
        )
    cap = max_long_side_pixel - max_long_side_pixel % factor
    if max(height, width) > cap:
        beta = cap / max(height, width)
    elif min(height, width) < MIN_SHORT_SIDE:
        beta = min(MIN_SHORT_SIDE / min(height, width), cap / max(height, width))
    else:
        beta = 1.0
    return (
        max(factor, round(height * beta / factor) * factor),
        max(factor, round(width * beta / factor) * factor),
    )


def _check_max_long_side_pixel(value: Any, factor: int) -> Optional[int]:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not MIN_LONG_SIDE_PIXEL <= value <= MAX_LONG_SIDE_PIXEL
        or value % factor
    ):
        raise ValueError(
            f"max_long_side_pixel must be a multiple of {factor} in "
            f"[{MIN_LONG_SIDE_PIXEL}, {MAX_LONG_SIDE_PIXEL}], got {value!r}"
        )
    return value


def _check_video_fps(value: Any) -> Optional[float]:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not MIN_VIDEO_FPS <= value <= MAX_VIDEO_FPS
    ):
        raise ValueError(
            f"video fps must be in [{MIN_VIDEO_FPS}, {MAX_VIDEO_FPS}], got {value!r}"
        )
    return float(value)


def _max_long_side_pixel(item: Any) -> Any:
    if isinstance(item, (ImageData, VideoData)):
        return item.max_long_side_pixel
    if isinstance(item, dict):
        return item.get("max_long_side_pixel")
    return None


def _video_fps(item: Any) -> Any:
    # The chat template path carries per-video fps in preprocess_kwargs.
    if isinstance(item, VideoData):
        return (item.preprocess_kwargs or {}).get("fps")
    if isinstance(item, dict):
        fps = item.get("fps")
        return (
            fps if fps is not None else (item.get("preprocess_kwargs") or {}).get("fps")
        )
    return None


def _image_size_to_long_side(
    width: int, height: int, factor: int, max_long_side_pixel: int
) -> Tuple[int, int]:
    new_h, new_w = _compute_aligned_size(height, width, factor, max_long_side_pixel)
    if new_h * new_w > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"image pixels exceed {MAX_IMAGE_PIXELS}, got {new_h * new_w} "
            f"({new_w}x{new_h})"
        )
    return new_h, new_w


def _image_size_to_max_pixels(
    width: int, height: int, factor: int, max_pixels: int
) -> Tuple[int, int]:
    return smart_resize(
        height=height, width=width, factor=factor, max_pixels=max_pixels
    )


def image_size_for_request(
    width: int, height: int, *, image_processor, max_pixels: Optional[int]
) -> Tuple[int, int]:
    factor = image_processor.patch_size * image_processor.merge_size
    if max_pixels is not None:
        return _image_size_to_max_pixels(width, height, factor, max_pixels)
    return _image_size_to_long_side(width, height, factor, DEFAULT_IMAGE_LONG_SIDE)


def _resize_image_to_long_side(
    image: Image.Image, factor: int, max_long_side_pixel: int
) -> Image.Image:
    width, height = image.size
    new_h, new_w = _image_size_to_long_side(width, height, factor, max_long_side_pixel)
    if (new_w, new_h) == image.size:
        return image
    return image.resize((new_w, new_h), Image.Resampling.BICUBIC)


def _resize_image_to_max_pixels(
    image: Image.Image, factor: int, max_pixels: int
) -> Image.Image:
    pixels = tvF.pil_to_tensor(image)
    height, width = pixels.shape[-2:]
    new_height, new_width = _image_size_to_max_pixels(width, height, factor, max_pixels)
    if (new_height, new_width) == (height, width):
        return image
    # Matches the HF torchvision backend; transforms v1 resize gives other pixels.
    resized = tvF.resize(
        pixels.unsqueeze(0),
        [new_height, new_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return Image.fromarray(resized[0].permute(1, 2, 0).numpy())


def _check_video_pixels(num_frames: int, height: int, width: int) -> None:
    total = num_frames * height * width
    if total > MAX_VIDEO_PIXELS:
        raise ValueError(
            f"video pixels exceed {MAX_VIDEO_PIXELS}, got {total} "
            f"({num_frames} frames of {width}x{height})"
        )


def _compute_sampled_frame_indices(
    total_frames: int,
    video_fps: float,
    fps: float,
    max_frames: Optional[int] = None,
) -> List[int]:
    """Frame indices must match SFT extract_frame.py constant-mode sampling (>=1/fps apart, always keep last) or eval diverges from training."""
    if total_frames <= 0 or video_fps <= 0 or fps <= 0:
        return [0] if total_frames > 0 else []

    read_time_interval = 1.0 / fps
    eps = 1e-4

    indices: List[int] = []
    prev_kept_ts = -float("inf")
    while True:
        if not indices:
            target_frame = 0
        else:
            target_ts = prev_kept_ts + read_time_interval - eps
            target_frame = math.ceil(target_ts * video_fps)
            target_frame = max(target_frame, indices[-1] + 1)
        if target_frame >= total_frames:
            break
        indices.append(target_frame)
        prev_kept_ts = target_frame / video_fps

    last_frame_idx = total_frames - 1
    last_ts = last_frame_idx / video_fps
    if indices and indices[-1] != last_frame_idx and last_ts - prev_kept_ts > eps:
        indices.append(last_frame_idx)

    if not indices:
        indices = [0]
    if max_frames is not None and len(indices) > max_frames > 0:
        last = indices[-1]
        if max_frames == 1:
            # max_frames == 1 would divide by (max_frames - 1) == 0 below; keep only the last frame.
            indices = [last]
        else:
            step = len(indices) / (max_frames - 1)
            indices = [indices[int(i * step)] for i in range(max_frames - 1)]
            indices.append(last)
    return indices


def sample_video_frames(
    vr,
    *,
    image_factor: int,
    max_size: Tuple[int, int],
    fps: Optional[float] = None,
    frame_max_size: Optional[int] = None,
    max_frames: Optional[int] = None,
    resize_fn=None,
    max_long_side_pixel: Optional[int] = None,
) -> Tuple[torch.Tensor, dict]:
    if fps is None:
        fps = 1.0
    if frame_max_size is None:
        frame_max_size = max_size[0]
    if fps <= 0:
        raise ValueError(f"video fps must be > 0, got {fps}")

    def resized_hw(height, width, default_long_side):
        return _compute_aligned_size(
            height, width, image_factor, max_long_side_pixel or default_long_side
        )

    def resize(video_tchw, size):
        if resize_fn is not None:
            return resize_fn(video_tchw, size)
        return torchvision.transforms.functional.resize(
            video_tchw, list(size), interpolation=InterpolationMode.BICUBIC
        )

    if isinstance(vr, torch.Tensor):
        video_tchw = vr
        num_frames, _, height, width = video_tchw.shape
        resized_size = resized_hw(height, width, max(max_size))
        _check_video_pixels(num_frames, *resized_size)
        resized = resize(video_tchw, resized_size)
        return resized, {
            "total_num_frames": resized.shape[0],
            "fps": None,
            "frames_indices": None,
        }

    total_frames = len(vr)
    video_fps = vr.avg_fps
    if video_fps <= 0 or total_frames <= 0:
        raise ValueError(
            f"Invalid video metadata: fps={video_fps}, frames={total_frames}"
        )
    indices = _compute_sampled_frame_indices(total_frames, video_fps, fps, max_frames)
    # Reject oversized videos before decoding the sampled frames.
    _check_video_pixels(len(indices), *resized_hw(*vr.frame_shape, frame_max_size))

    video_tchw = vr.get_frames_as_tensor(indices)
    video_tchw = video_tchw.permute(0, 3, 1, 2).float()
    # Container metadata may ignore rotation; size from the decoded frames.
    _, _, height, width = video_tchw.shape
    resized_size = resized_hw(height, width, frame_max_size)
    _check_video_pixels(len(indices), *resized_size)
    resized = resize(video_tchw, resized_size)
    return resized, {
        "total_num_frames": total_frames,
        "fps": video_fps,
        "frames_indices": indices,
    }


def video_resize_config(video_processor) -> Tuple[int, Tuple[int, int]]:
    image_factor = video_processor.patch_size * video_processor.merge_size
    # Newer M3 video processors expose max_pixels (area) instead of max_size; derive an equivalent (max_w, max_h) cap.
    max_size = getattr(video_processor, "max_size", None)
    if max_size is None:
        max_pixels = getattr(video_processor, "max_pixels", None)
        if max_pixels is not None:
            side = int(math.isqrt(int(max_pixels)))
            side -= side % image_factor
            max_size = (side, side)
        else:
            max_size = video_processor._max_size_from_size(video_processor.size)
    assert max_size is not None, "video processor max_size is required"
    return image_factor, max_size


def resize_images_for_request(
    images: list, image_data: list, *, image_processor, max_pixels: Optional[int]
) -> list:
    # The HF image processor takes one resize setting per call, so every image
    # is resized here; one without the option uses DEFAULT_IMAGE_LONG_SIDE,
    # or the HF area cap when the server sets an image max_pixels.
    factor = image_processor.patch_size * image_processor.merge_size
    limits = [
        _check_max_long_side_pixel(_max_long_side_pixel(item), factor)
        for item in image_data or []
    ]
    if len(limits) != len(images):
        if any(limit is not None for limit in limits):
            raise ValueError(
                f"max_long_side_pixel needs one loaded image per image item, "
                f"got {len(images)} images for {len(limits)} items"
            )
        limits = [None] * len(images)
    resized = []
    for image, limit in zip(images, limits):
        if not isinstance(image, Image.Image):
            raise ValueError(
                f"max_long_side_pixel requires raw image input, got "
                f"{type(image).__name__}"
            )
        if limit is None and max_pixels is not None:
            resized.append(_resize_image_to_max_pixels(image, factor, max_pixels))
        else:
            resized.append(
                _resize_image_to_long_side(
                    image,
                    factor,
                    DEFAULT_IMAGE_LONG_SIDE if limit is None else limit,
                )
            )
    return resized


def video_frame_timestamps(
    metadata: dict, num_frames: int, temporal_patch_size: int
) -> Optional[List[float]]:
    fps = metadata.get("fps")
    indices = metadata.get("frames_indices")
    if fps is None or indices is None:
        return None
    return [
        indices[min(frame * temporal_patch_size, len(indices) - 1)] / fps
        for frame in range(num_frames)
    ]
