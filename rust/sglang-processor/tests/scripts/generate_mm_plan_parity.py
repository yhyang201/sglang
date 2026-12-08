import argparse
import asyncio
import base64
import hashlib
import io
import json
import random
import struct
from pathlib import Path
from types import SimpleNamespace

import blake3
import numpy as np
import PIL
import torch
from huggingface_hub import HfApi, snapshot_download
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from transformers import AutoConfig

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.multimodal.media_io import ImageData  # noqa: E402
from sglang.srt.multimodal.processors import minimax_m3_vl  # noqa: E402
from sglang.srt.multimodal.processors.minimax_m3_vl import (  # noqa: E402
    MiniMaxM3VLProcessor,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

CRATE = Path(__file__).resolve().parents[2]
FIXTURES = CRATE / "tests" / "fixtures" / "mm_plan_parity"
IMAGES = FIXTURES / "images"
PROCESSOR_FILES = [
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer*",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template*",
]


def gradient(width, height, channels=3):
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack(
        [
            x * 255 // max(width - 1, 1),
            y * 255 // max(height - 1, 1),
            (x // 8 + y // 8) % 256,
            x % 200,
        ],
        axis=-1,
    )[..., :channels]
    return base.astype(np.uint8)


def encode(image, fmt, **options):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def rgb(width=120, height=90):
    return Image.fromarray(gradient(width, height))


def blank_png(width, height):
    return encode(Image.new("1", (width, height)), "PNG", optimize=True)


def animated(fmt, **options):
    frames = [rgb(), rgb().transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    return encode(
        frames[0], fmt, save_all=True, append_images=frames[1:], duration=100, **options
    )


def gray16_png():
    width, height = 120, 90
    samples = np.arange(width * height, dtype=np.uint16).reshape(height, width)
    return encode(Image.fromarray(samples), "PNG")


def tiff_orientation(value, order="<", kind=3, tag=0x0112):
    head = (b"II*\x00" if order == "<" else b"MM\x00*") + struct.pack(order + "L", 8)
    data = {
        1: bytes([value, 0, 0, 0]),
        3: struct.pack(order + "HH", value, 0),
        4: struct.pack(order + "L", value),
    }[kind]
    entry = struct.pack(order + "HHL", tag, kind, 1) + data
    return (
        b"Exif\x00\x00"
        + head
        + struct.pack(order + "H", 1)
        + entry
        + struct.pack(order + "L", 0)
    )


def xmp_attribute(value):
    return (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description '
        b'tiff:Orientation="%d"/></rdf:RDF></x:xmpmeta>' % value
    )


def xmp_element(value):
    return (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description>'
        b"<tiff:Orientation>%d</tiff:Orientation></rdf:Description></rdf:RDF>"
        b"</x:xmpmeta>" % value
    )


def saved(fmt, **options):
    return lambda: encode(rgb(), fmt, **options)


def xmp_png(value):
    info = PngInfo()
    info.add_itxt("XML:com.adobe.xmp", xmp_attribute(value).decode())
    return encode(rgb(), "PNG", pnginfo=info)


SIZES = [
    (640, 480),
    (1920, 1080),
    (1080, 1920),
    (4000, 3000),
    (3000, 4000),
    (2016, 2016),
    (2017, 2017),
    (2015, 1000),
    (2030, 2044),
    (512, 512),
    (1, 1),
    (27, 27),
    (28, 28),
    (50, 60),
    (111, 111),
    (112, 112),
    (113, 200),
    (100, 3000),
    (56, 2016),
    (126, 126),
    (154, 154),
    (182, 182),
    (126, 154),
    (2000, 10),
    (10, 2000),
    (1000, 5),
    (5000, 30),
    (300, 200),
]
REJECTED_SIZES = [(2001, 10), (10, 2001), (4020, 20)]

FORMATS = {
    "rgb.png": saved("PNG"),
    "gray.png": lambda: encode(rgb().convert("L"), "PNG"),
    "gray_alpha.png": lambda: encode(
        Image.fromarray(gradient(120, 90, 2), "LA"), "PNG"
    ),
    "palette.png": lambda: encode(rgb().convert("P"), "PNG"),
    "rgba.png": lambda: encode(Image.fromarray(gradient(120, 90, 4), "RGBA"), "PNG"),
    "gray16.png": gray16_png,
    "rgb.jpg": saved("JPEG", quality=90),
    "rgb_444.jpg": saved("JPEG", quality=95, subsampling=0),
    "progressive.jpg": saved("JPEG", quality=85, progressive=True),
    "cmyk.jpg": lambda: encode(rgb().convert("CMYK"), "JPEG"),
    "gray.jpg": lambda: encode(rgb().convert("L"), "JPEG"),
    "animated.gif": lambda: animated("GIF"),
    "lossy.webp": saved("WEBP", quality=80),
    "lossless.webp": saved("WEBP", lossless=True),
    "alpha.webp": lambda: encode(
        Image.fromarray(gradient(120, 90, 4), "RGBA"), "WEBP", quality=80
    ),
    "animated.webp": lambda: animated("WEBP"),
    "rgb.bmp": saved("BMP"),
    "gray.bmp": lambda: encode(rgb().convert("L"), "BMP"),
    **{
        f"exif_{value}.jpg": saved("JPEG", exif=tiff_orientation(value))
        for value in range(10)
    },
    "exif_big_endian_6.jpg": saved("JPEG", exif=tiff_orientation(6, ">")),
    "exif_long_6.jpg": saved("JPEG", exif=tiff_orientation(6, kind=4)),
    "exif_byte_8.jpg": saved("JPEG", exif=tiff_orientation(8, kind=1)),
    "exif_6.png": saved("PNG", exif=tiff_orientation(6)),
    "exif_8.webp": saved("WEBP", exif=tiff_orientation(8)),
    "xmp_6.jpg": saved("JPEG", xmp=xmp_attribute(6)),
    "xmp_element_8.webp": saved("WEBP", xmp=xmp_element(8)),
    "xmp_6.png": lambda: xmp_png(6),
    "exif_1_xmp_6.jpg": saved("JPEG", exif=tiff_orientation(1), xmp=xmp_attribute(6)),
    "exif_other_tag_xmp_5.jpg": saved(
        "JPEG", exif=tiff_orientation(6, tag=0x0131), xmp=xmp_attribute(5)
    ),
    "exif_garbage_xmp_6.jpg": saved(
        "JPEG", exif=b"Exif\x00\x00garbagegarbage", xmp=xmp_attribute(6)
    ),
    "exif_truncated_xmp_6.jpg": saved(
        "JPEG", exif=tiff_orientation(6)[:16], xmp=xmp_attribute(6)
    ),
}


def blank(width, height):
    return f"blank_{width}x{height}.png"


CORPUS = {
    **FORMATS,
    **{
        blank(width, height): (
            lambda width=width, height=height: blank_png(width, height)
        )
        for width, height in SIZES + REJECTED_SIZES
    },
}


def corpus_bytes(name):
    path = IMAGES / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(CORPUS[name]())
    return path.read_bytes()


def cases():
    for width, height in SIZES + REJECTED_SIZES:
        yield (f"size_{width}x{height}", [blank(width, height)], [None], "one")
    for name in FORMATS:
        yield (f"format_{name}", [name], [None], "one")
    for width, height in [
        (4000, 3000),
        (300, 200),
        (50, 60),
        (100, 3000),
        (2016, 2016),
    ]:
        for limit in (112, 448, 1008, 2800, 3584):
            yield (
                f"limit_{limit}_{width}x{height}",
                [blank(width, height)],
                [limit],
                "one",
            )
    for limit in (84, 100, 2017, 3612, 0, -28):
        yield (f"bad_limit_{limit}", [blank(640, 480)], [limit], "one")
    mixed = [blank(640, 480), "rgb.jpg", "lossy.webp"]
    yield ("three_images_adjacent", mixed, [None, None, None], "adjacent")
    yield ("three_images_interleaved", mixed, [None, 448, 1008], "interleaved")
    yield ("same_image_twice", [blank(512, 512)] * 2, [None, 1008], "interleaved")
    yield ("more_placeholders_than_images", [blank(512, 512)], [None], "extra_token")
    yield ("more_images_than_placeholders", mixed[:2], [None, None], "missing_token")
    yield ("extra_image_with_limit", mixed[:2], [None, 448], "missing_token")
    yield ("extra_image_with_bad_limit", mixed[:2], [None, 100], "missing_token")
    yield ("images_without_placeholders", mixed[:1], [None], "no_token")
    yield ("limited_image_without_placeholders", mixed[:1], [100], "no_token")
    yield ("already_expanded", [blank(640, 480)], [None], "expanded")
    yield ("stray_start_token", [blank(640, 480)], [None], "stray_start")


class PythonPath:
    def __init__(self, model_dir):
        server_args = SimpleNamespace(
            model_impl="sglang",
            mm_feature_transport="cpu",
            mm_enable_dp_encoder=False,
            image_processor_backend="auto",
            skip_tokenizer_init=False,
            mm_preprocess_cache_size_mb=0,
            trust_mm_content_hashes=False,
            tp_size=1,
            dist_init_addr=None,
            mm_process_config={},
            mm_io_worker_num=1,
            mm_processor_worker_num=1,
            tokenizer_worker_num=1,
            base_gpu_id=0,
            rl_on_policy_target=None,
            allowed_media_domains=[],
            media_url_max_file_size_mb=64,
        )
        publish(
            ServerArgs(
                model_path=str(model_dir),
                model_impl="sglang",
                device="cpu",
                mm_feature_transport="cpu",
            ),
            role="tokenizer",
        )
        self.hf_config = AutoConfig.from_pretrained(model_dir)
        processor = get_processor(str(model_dir))
        self.processor = MiniMaxM3VLProcessor(
            self.hf_config, server_args, processor, None, skip_mm_pool=True
        )
        MiniMaxM3VLProcessor.gpu_image_decode = False
        self.processor._fast_image_processor_device = lambda _processor: "cpu"
        self.processor.__dict__["feature_dtype"] = torch.bfloat16
        image_processor = processor.image_processor
        self.spec = {
            "image_token_id": self.processor.IM_TOKEN_ID,
            "image_start_token_id": self.processor.IM_START_TOKEN_ID,
            "image_end_token_id": self.processor.IM_END_TOKEN_ID,
            "patch_size": image_processor.patch_size,
            "merge_size": image_processor.merge_size,
            "default_long_side": minimax_m3_vl.DEFAULT_IMAGE_LONG_SIDE,
            "max_pixels": self.processor.image_config.get("max_pixels"),
        }
        self.processor_info = {
            "processor_class": type(processor).__name__,
            "image_processor_class": type(image_processor).__name__,
            "image_processor_max_size": list(image_processor.max_size),
            "image_config": self.processor.image_config,
        }

    def close(self):
        self.processor.io_executor.shutdown()
        self.processor.cpu_executor.shutdown()
        reset_context()

    def text(self, text):
        return self.processor._processor.tokenizer.encode(
            text, add_special_tokens=False
        )

    def prompt(self, layout, num_images):
        image = self.spec["image_token_id"]
        start = self.spec["image_start_token_id"]
        end = self.spec["image_end_token_id"]
        tail = self.text("Describe.")
        if layout in ("one", "adjacent"):
            return [image] * num_images + tail
        if layout == "interleaved":
            ids = self.text("First:")
            for index in range(num_images):
                ids += [image] + self.text(f" then item {index}.")
            return ids + tail
        if layout == "extra_token":
            return [image] * (num_images + 1) + tail
        if layout == "missing_token":
            return [image] * (num_images - 1) + tail
        if layout == "expanded":
            factor = self.spec["patch_size"] * self.spec["merge_size"]
            height, width = minimax_m3_vl._compute_aligned_size(
                480, 640, factor, self.spec["default_long_side"]
            )
            return [start] + [image] * (height * width // factor**2) + [end] + tail
        if layout == "no_token":
            return tail
        if layout == "stray_start":
            return [start] + tail + [image]
        raise ValueError(layout)

    def run(self, input_ids, images, limits):
        image_data = [
            ImageData(
                url="data:application/octet-stream;base64,"
                + base64.b64encode(data).decode(),
                max_long_side_pixel=limit,
            )
            for data, limit in zip(images, limits)
        ]
        output = asyncio.run(
            self.processor.process_mm_data_async(
                image_data=image_data,
                audio_data=None,
                input_text=list(input_ids),
                request_obj=SimpleNamespace(
                    video_data=None, audio_data=None, rid="parity"
                ),
            )
        )
        return {
            "input_ids_sha256": hashlib.sha256(
                np.asarray(output.input_ids, dtype="<i4").tobytes()
            ).hexdigest(),
            "num_input_ids": len(output.input_ids),
            "offsets": [list(item.offsets[0]) for item in output.mm_items],
            "num_offsets": [len(item.offsets) for item in output.mm_items],
            "image_grid_thw": [
                torch.as_tensor(item.image_grid_thw).flatten().tolist()
                for item in output.mm_items
            ],
            "feature_shapes": [list(item.feature.shape) for item in output.mm_items],
            "digests": [
                "blake3:" + blake3.blake3(data).hexdigest()
                for data in images[: len(output.mm_items)]
            ],
        }


def record(path, input_ids, images, limits):
    try:
        return {"expected": path.run(input_ids, images, limits)}
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}


def dump(fixture):
    lines = [
        f"  {json.dumps(key)}: {json.dumps(value)}"
        for key, value in fixture.items()
        if key != "cases"
    ]
    cases = ",\n".join(f"    {json.dumps(case)}" for case in fixture["cases"])
    return "{\n" + ",\n".join(lines) + ',\n  "cases": [\n' + cases + "\n  ]\n}\n"


def sweep_sides():
    rng = random.Random(0)
    sides = set(range(1, 301))
    for cap in (112, 1008, 2016, 3584):
        sides.update(range(cap - 30, cap + 31))
    sides.update(rng.randrange(301, 12001) for _ in range(160))
    sides.update(14 * k + d for k in range(1, 300, 7) for d in (-1, 0, 1))
    return sorted(sides)


def planned_size(height, width, limit, spec):
    factor = spec["patch_size"] * spec["merge_size"]
    try:
        checked = minimax_m3_vl._check_max_long_side_pixel(limit, factor)
        new_h, new_w = minimax_m3_vl._compute_aligned_size(
            height,
            width,
            factor,
            spec["default_long_side"] if checked is None else checked,
        )
    except ValueError:
        return None
    if new_h * new_w > minimax_m3_vl.MAX_IMAGE_PIXELS:
        return None
    tokens = (
        (new_h // spec["patch_size"])
        * (new_w // spec["patch_size"])
        // spec["merge_size"] ** 2
    )
    return new_h, new_w, tokens


def sweep(spec):
    sides = sweep_sides()
    limits = []
    for limit in (None, 112, 1008, 3584):
        digest = hashlib.sha256()
        rejected = 0
        for height in sides:
            for width in sides:
                planned = planned_size(height, width, limit, spec)
                rejected += planned is None
                digest.update(struct.pack("<3I", *(planned or (0, 0, 0))))
        limits.append(
            {"limit": limit, "rejected": rejected, "sha256": digest.hexdigest()}
        )
    return {"sides": sides, "limits": limits}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--revision")
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(args.model).sha
    model_dir = Path(
        snapshot_download(args.model, revision=revision, allow_patterns=PROCESSOR_FILES)
    )
    path = PythonPath(model_dir)
    fixture = {
        "model": args.model,
        "revision": revision,
        "pillow": PIL.__version__,
        "processor": path.processor_info,
        "spec": path.spec,
        "sweep": sweep(path.spec),
        "cases": [],
    }
    for name, image_names, limits, layout in cases():
        input_ids = path.prompt(layout, len(image_names))
        images = [corpus_bytes(image) for image in image_names]
        case = {
            "name": name,
            "images": image_names,
            "limits": limits,
            "input_ids": input_ids,
            **record(path, input_ids, images, limits),
        }
        fixture["cases"].append(case)
        print(name, case.get("error", "ok"))
    path.close()
    out = FIXTURES / f"{args.model.split('/')[-1].lower()}.json"
    out.write_text(dump(fixture))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
