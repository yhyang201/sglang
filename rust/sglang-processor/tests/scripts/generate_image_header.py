import io
import json
import struct
from pathlib import Path

import PIL
from PIL import ExifTags, Image, PngImagePlugin

UNSUPPORTED = {"tiff"}
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/image_header/pillow.json"


def xmp(orientation, attribute=True):
    value = (
        f'tiff:Orientation="{orientation}"/>'
        if attribute
        else f"><tiff:Orientation>{orientation}</tiff:Orientation></rdf:Description>"
    )
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf='
        '"http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description '
        f'xmlns:tiff="http://ns.adobe.com/tiff/1.0/" {value}'
        "</rdf:RDF></x:xmpmeta>"
    ).encode()


def image(width, height, mode="RGB"):
    return Image.new(mode, (width, height), 128 if mode in ("L", "P") else None)


def save(img, fmt, **options):
    buffer = io.BytesIO()
    img.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def exif(orientation=None, **tags):
    data = Image.Exif()
    if orientation is not None:
        data[ExifTags.Base.Orientation] = orientation
    for name, value in tags.items():
        data[getattr(ExifTags.Base, name)] = value
    return data


def png_xmp(img, packet):
    return save(img, "PNG", pnginfo=_itxt(packet))


def bmp_core(width, height):
    pixels = b"\0" * (((width * 3 + 3) & ~3) * height)
    header = struct.pack("<IHHHH", 12, width, height, 1, 24)
    return (
        b"BM"
        + struct.pack("<IHHI", 14 + 12 + len(pixels), 0, 0, 26)
        + header
        + pixels
    )


def top_down(data):
    height = struct.unpack_from("<i", data, 22)[0]
    return data[:22] + struct.pack("<i", -height) + data[26:]


def cases():
    yield "png", save(image(37, 19), "PNG")
    yield "png_rgba", save(image(5, 3, "RGBA"), "PNG")
    yield "png_palette", save(image(64, 7, "P"), "PNG")
    yield "png_exif_6", save(image(40, 10), "PNG", exif=exif(6))
    yield "png_xmp_8", png_xmp(image(40, 10), xmp(8))
    yield "png_xmp_element_5", png_xmp(image(40, 10), xmp(5, attribute=False))
    yield "png_exif_3_xmp_6", save(
        image(40, 10), "PNG", exif=exif(3), pnginfo=_itxt(xmp(6))
    )
    yield "png_exif_without_orientation_xmp_7", save(
        image(40, 10), "PNG", exif=exif(Make="x"), pnginfo=_itxt(xmp(7))
    )
    yield "jpeg", save(image(33, 17), "JPEG")
    yield "jpeg_gray", save(image(16, 50, "L"), "JPEG")
    yield "jpeg_cmyk", save(image(20, 30, "CMYK"), "JPEG")
    yield "jpeg_progressive", save(image(300, 7), "JPEG", progressive=True)
    for orientation in range(1, 9):
        yield f"jpeg_exif_{orientation}", save(
            image(60, 20), "JPEG", exif=exif(orientation)
        )
    yield "jpeg_exif_0", save(image(60, 20), "JPEG", exif=exif(0))
    yield "jpeg_exif_9", save(image(60, 20), "JPEG", exif=exif(9))
    yield "jpeg_xmp_6", save(image(60, 20), "JPEG", xmp=xmp(6))
    yield "jpeg_exif_without_orientation_xmp_8", save(
        image(60, 20), "JPEG", exif=exif(Make="x"), xmp=xmp(8)
    )
    yield "jpeg_exif_2_xmp_6", save(image(60, 20), "JPEG", exif=exif(2), xmp=xmp(6))
    yield "gif", save(image(31, 17, "P"), "GIF")
    frames = [image(31, 17, "P"), image(8, 4, "P")]
    yield "gif_animated", save(frames[0], "GIF", save_all=True, append_images=frames[1:])
    yield "webp_lossy", save(image(45, 23), "WEBP")
    yield "webp_lossless", save(image(45, 23), "WEBP", lossless=True)
    yield "webp_alpha", save(image(45, 23, "RGBA"), "WEBP")
    yield "webp_exif_8", save(image(45, 23), "WEBP", exif=exif(8))
    yield "webp_xmp_6", save(image(45, 23), "WEBP", xmp=xmp(6))
    yield "webp_animated", save(
        image(45, 23), "WEBP", save_all=True, append_images=[image(45, 23)]
    )
    yield "bmp", save(image(13, 9), "BMP")
    yield "bmp_top_down", top_down(save(image(13, 9), "BMP"))
    yield "bmp_core_header", bmp_core(13, 9)
    yield "png_truncated_header", save(image(37, 19), "PNG")[:20]
    yield "png_truncated_pixels", save(image(37, 19), "PNG")[:-20]
    yield "jpeg_truncated_header", save(image(33, 17), "JPEG")[:100]
    yield "jpeg_zero_width", _jpeg_with_size(save(image(33, 17), "JPEG"), 0, 17)
    yield "gif_truncated", save(image(31, 17, "P"), "GIF")[:8]
    yield "tiff", save(image(10, 10), "TIFF")
    yield "garbage", b"not an image at all"
    yield "empty", b""


def _itxt(packet):
    info = PngImagePlugin.PngInfo()
    info.add_itxt("XML:com.adobe.xmp", packet.decode())
    return info


def _jpeg_with_size(data, width, height):
    at = 2
    while at < len(data):
        marker = data[at + 1]
        length = struct.unpack_from(">H", data, at + 2)[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return (
                data[: at + 5]
                + struct.pack(">HH", height, width)
                + data[at + 9 :]
            )
        at += 2 + length
    raise ValueError("no SOF marker")


def pillow(data):
    try:
        img = Image.open(io.BytesIO(data))
    except Exception as error:  # noqa: BLE001
        return {"error": type(error).__name__}
    try:
        orientation = img.getexif().get(ExifTags.Base.Orientation, 1)
    except Exception:  # noqa: BLE001
        orientation = 1
    result = {
        "width": img.width,
        "height": img.height,
        "orientation": orientation if orientation in range(2, 9) else 1,
    }
    try:
        img.load()
        result["loads"] = True
    except Exception:  # noqa: BLE001
        result["loads"] = False
    return result


def main():
    fixture = {
        "pillow": PIL.__version__,
        "cases": [
            {
                "name": name,
                "data": data.hex(),
                **pillow(data),
                **({"unsupported": True} if name in UNSUPPORTED else {}),
            }
            for name, data in cases()
        ],
    }
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        '{"pillow": '
        + json.dumps(fixture["pillow"])
        + ', "cases": [\n'
        + ",\n".join(json.dumps(case) for case in fixture["cases"])
        + "\n]}\n"
    )
    print(f"{FIXTURE.name}: {len(fixture['cases'])} cases")


if __name__ == "__main__":
    main()
