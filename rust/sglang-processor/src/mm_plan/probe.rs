use crate::ProcessorError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSize {
    pub height: u32,
    pub width: u32,
}

#[derive(Default)]
struct Header<'a> {
    size: Option<ImageSize>,
    exif: Option<Vec<u8>>,
    xmp: Option<&'a [u8]>,
}

const EXIF_PREFIX: &[u8] = b"Exif\0\0";
const JPEG_XMP_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const PNG_XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp";
const ORIENTATION_TAG: u32 = 0x0112;

fn invalid(message: &str) -> ProcessorError {
    ProcessorError::InvalidRequest(format!("image header: {message}"))
}

fn be16(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(2)?)?;
    Some(u32::from(u16::from_be_bytes([bytes[0], bytes[1]])))
}

fn le16(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(2)?)?;
    Some(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])))
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn le32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn le24(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(3)?)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]))
}

fn png(data: &[u8]) -> Header<'_> {
    let mut header = Header::default();
    let mut at = 8;
    while at < data.len()
        && let (Some(length), Some(kind)) = (be32(data, at), data.get(at + 4..at + 8))
    {
        let end = (at + 8).saturating_add(length as usize);
        let Some(body) = data.get(at + 8..end) else {
            break;
        };
        match kind {
            b"IHDR" => {
                if let (Some(width), Some(height)) = (be32(body, 0), be32(body, 4)) {
                    header.size = Some(ImageSize { height, width });
                }
            }
            b"eXIf" => header.exif = Some(body.to_vec()),
            b"iTXt" => {
                if let Some(text) = png_xmp_text(body) {
                    header.xmp = Some(text);
                }
            }
            b"IEND" => break,
            _ => {}
        }
        at = end.saturating_add(4);
    }
    header
}

fn png_xmp_text(body: &[u8]) -> Option<&[u8]> {
    let rest = body.strip_prefix(PNG_XMP_KEYWORD)?.strip_prefix(b"\0")?;
    let (&compressed, rest) = rest.split_first()?;
    let rest = rest.get(1..)?;
    if compressed != 0 {
        return None;
    }
    let mut parts = rest.splitn(3, |&byte| byte == 0);
    parts.next()?;
    parts.next()?;
    parts.next()
}

fn jpeg(data: &[u8]) -> Header<'_> {
    let mut header = Header::default();
    let mut at = 2;
    loop {
        while data.get(at).is_some_and(|&byte| byte != 0xFF) {
            at += 1;
        }
        while data.get(at) == Some(&0xFF) {
            at += 1;
        }
        let Some(&marker) = data.get(at) else {
            break;
        };
        at += 1;
        if matches!(marker, 0x00 | 0x01 | 0xD0..=0xD8) {
            continue;
        }
        if matches!(marker, 0xD9 | 0xDA) {
            break;
        }
        let Some(length) = be16(data, at) else {
            break;
        };
        let end = at + length as usize;
        let Some(body) = data.get(at + 2..end) else {
            break;
        };
        match marker {
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                if let (Some(height), Some(width)) = (be16(body, 1), be16(body, 3)) {
                    header.size = Some(ImageSize { height, width });
                }
            }
            0xE1 if body.starts_with(EXIF_PREFIX) => match &mut header.exif {
                Some(exif) => exif.extend_from_slice(&body[EXIF_PREFIX.len()..]),
                None => header.exif = Some(body.to_vec()),
            },
            0xE1 if body.starts_with(JPEG_XMP_PREFIX) => {
                header.xmp = Some(&body[JPEG_XMP_PREFIX.len()..]);
            }
            _ => {}
        }
        at = end;
    }
    header
}

fn gif(data: &[u8]) -> Header<'_> {
    let size = match (le16(data, 6), le16(data, 8)) {
        (Some(width), Some(height)) => Some(ImageSize { height, width }),
        _ => None,
    };
    Header {
        size,
        ..Header::default()
    }
}

fn webp_frame_size(kind: &[u8], body: &[u8]) -> Option<ImageSize> {
    match kind {
        b"VP8X" => Some(ImageSize {
            width: le24(body, 4)? + 1,
            height: le24(body, 7)? + 1,
        }),
        b"VP8L" => {
            if *body.first()? != 0x2F {
                return None;
            }
            let bits = le32(body, 1)?;
            Some(ImageSize {
                width: (bits & 0x3FFF) + 1,
                height: ((bits >> 14) & 0x3FFF) + 1,
            })
        }
        b"VP8 " => {
            if body.get(3..6)? != [0x9D, 0x01, 0x2A] {
                return None;
            }
            Some(ImageSize {
                width: le16(body, 6)? & 0x3FFF,
                height: le16(body, 8)? & 0x3FFF,
            })
        }
        _ => None,
    }
}

fn webp(data: &[u8]) -> Header<'_> {
    let mut header = Header::default();
    let mut at = 12;
    while at < data.len()
        && let (Some(kind), Some(length)) = (data.get(at..at + 4), le32(data, at + 4))
    {
        let start = at + 8;
        let end = start.saturating_add(length as usize);
        let body = data.get(start..end.min(data.len())).unwrap_or(&[]);
        match kind {
            b"EXIF" if header.exif.is_none() => header.exif = Some(body.to_vec()),
            b"XMP " if header.xmp.is_none() => header.xmp = Some(body),
            _ if header.size.is_none() => header.size = webp_frame_size(kind, body),
            _ => {}
        }
        at = end.saturating_add(length as usize & 1);
    }
    header
}

fn bmp(data: &[u8]) -> Header<'_> {
    let size = if le32(data, 14) == Some(12) {
        match (le16(data, 18), le16(data, 20)) {
            (Some(width), Some(height)) => Some(ImageSize { height, width }),
            _ => None,
        }
    } else {
        match (le32(data, 18), le32(data, 22)) {
            (Some(width), Some(height)) => Some(ImageSize {
                width: (width as i32).unsigned_abs(),
                height: (height as i32).unsigned_abs(),
            }),
            _ => None,
        }
    };
    Header {
        size,
        ..Header::default()
    }
}

enum ExifOrientation {
    Malformed,
    Missing,
    Value(u32),
}

fn exif_orientation(mut exif: &[u8]) -> ExifOrientation {
    while let Some(rest) = exif.strip_prefix(EXIF_PREFIX) {
        exif = rest;
    }
    if exif.is_empty() {
        return ExifOrientation::Missing;
    }
    let big_endian = match exif.get(..4) {
        Some(b"MM\0*") => true,
        Some(b"II*\0") => false,
        _ => return ExifOrientation::Malformed,
    };
    let read16 = |at: usize| {
        if big_endian {
            be16(exif, at)
        } else {
            le16(exif, at)
        }
    };
    let read32 = |at: usize| {
        if big_endian {
            be32(exif, at)
        } else {
            le32(exif, at)
        }
    };
    let Some(directory) = read32(4) else {
        return ExifOrientation::Malformed;
    };
    let directory = directory as usize;
    let mut orientation = ExifOrientation::Missing;
    let Some(entries) = read16(directory) else {
        return orientation;
    };
    for index in 0..entries as usize {
        let at = directory + 2 + index * 12;
        let (Some(tag), Some(kind), Some(count)) = (read16(at), read16(at + 2), read32(at + 4))
        else {
            break;
        };
        if tag != ORIENTATION_TAG {
            continue;
        }
        let unit = match kind {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 => 8,
            _ => continue,
        };
        let size = u64::from(count) * unit;
        if size == 0 {
            continue;
        }
        if size > 4 {
            let offset = read32(at + 8).unwrap_or(u32::MAX) as u64;
            if offset + size <= exif.len() as u64 {
                orientation = ExifOrientation::Value(0);
            }
            continue;
        }
        let value = match (kind, count) {
            (6, 1) => exif.get(at + 8).map(|&byte| u32::from(byte)),
            (3 | 8, 1) => read16(at + 8),
            (4 | 9 | 13, 1) => read32(at + 8),
            _ => Some(0),
        };
        orientation = ExifOrientation::Value(value.unwrap_or(0));
    }
    orientation
}

fn xmp_orientation(xmp: &[u8]) -> Option<u32> {
    const KEY: &[u8] = b"tiff:Orientation";
    let mut at = 0;
    while let Some(found) = xmp[at..]
        .windows(KEY.len())
        .position(|window| window == KEY)
    {
        let rest = &xmp[at + found + KEY.len()..];
        let digit = rest
            .strip_prefix(b"=\"")
            .or_else(|| rest.strip_prefix(b">"))
            .and_then(|rest| rest.first())
            .filter(|byte| byte.is_ascii_digit());
        if let Some(&digit) = digit {
            return Some(u32::from(digit - b'0'));
        }
        at += found + 1;
    }
    None
}

fn swaps_sides(header: &Header<'_>) -> bool {
    let orientation = match header.exif.as_deref().map(exif_orientation) {
        Some(ExifOrientation::Malformed) => return false,
        Some(ExifOrientation::Value(value)) => Some(value),
        Some(ExifOrientation::Missing) | None => header.xmp.and_then(xmp_orientation),
    };
    matches!(orientation, Some(5..=8))
}

pub fn probe_image_size(data: &[u8]) -> Result<ImageSize, ProcessorError> {
    probe(data, true)
}

pub fn probe_stored_image_size(data: &[u8]) -> Result<ImageSize, ProcessorError> {
    probe(data, false)
}

fn probe(data: &[u8], oriented: bool) -> Result<ImageSize, ProcessorError> {
    let header = if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        png(data)
    } else if data.starts_with(&[0xFF, 0xD8]) {
        jpeg(data)
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        gif(data)
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        webp(data)
    } else if data.starts_with(b"BM") {
        bmp(data)
    } else {
        return Err(invalid("unsupported image format"));
    };
    let Some(size) = header.size else {
        return Err(invalid("truncated or malformed header"));
    };
    if size.height == 0 || size.width == 0 {
        return Err(invalid("empty image"));
    }
    if oriented && swaps_sides(&header) {
        return Ok(ImageSize {
            height: size.width,
            width: size.height,
        });
    }
    Ok(size)
}
