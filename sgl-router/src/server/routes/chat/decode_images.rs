// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::server::error::ApiError;
use crate::server::metrics::DecodeImageSizes;
use base64::prelude::{Engine as _, BASE64_STANDARD};
use bytes::Bytes;
use serde_json::{json, Value};
use sglang_processor::read_image_header;

pub(super) const DECODE_IMAGE_URL: &str = "data:,";

pub(super) fn image_sizes(sources: &[String]) -> Result<Vec<Value>, DecodeImageSizes> {
    sources.iter().map(|source| image_size(source)).collect()
}

fn image_size(source: &str) -> Result<Value, DecodeImageSizes> {
    let (header, data) = source
        .strip_prefix("data:")
        .ok_or(DecodeImageSizes::NotInline)?
        .split_once(',')
        .ok_or(DecodeImageSizes::UnreadableHeader)?;
    if !header.ends_with(";base64") {
        return Err(DecodeImageSizes::UnreadableHeader);
    }
    let bytes = BASE64_STANDARD
        .decode(data)
        .map_err(|_| DecodeImageSizes::UnreadableHeader)?;
    let image = read_image_header(&bytes).ok_or(DecodeImageSizes::UnreadableHeader)?;
    Ok(match image.orientation {
        1 => json!([image.width, image.height]),
        orientation => json!([image.width, image.height, orientation]),
    })
}

pub(super) fn decode_body(body: &Bytes, sizes: &[Value]) -> Result<Option<Bytes>, ApiError> {
    let mut value: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::Internal(anyhow::Error::new(e).context("re-parse outgoing body")))?;
    let urls: Vec<&mut Value> = value["messages"]
        .as_array_mut()
        .into_iter()
        .flatten()
        .filter_map(|message| message.get_mut("content")?.as_array_mut())
        .flatten()
        .filter(|part| part["type"] == "image_url")
        .filter_map(|part| part.get_mut("image_url")?.get_mut("url"))
        .collect();
    if urls.len() != sizes.len() || urls.iter().any(|url| !url.is_string()) {
        return Ok(None);
    }
    for url in urls {
        *url = DECODE_IMAGE_URL.into();
    }
    let Some(fields) = value.as_object_mut() else {
        return Ok(None);
    };
    fields.insert("image_sizes".into(), Value::Array(sizes.to_vec()));
    let bytes = serde_json::to_vec(&value).map_err(|e| {
        ApiError::Internal(anyhow::Error::new(e).context("serialize decode request body"))
    })?;
    Ok(Some(Bytes::from(bytes)))
}

#[cfg(test)]
pub(super) fn png_data_url(width: u32, height: u32, exif_orientation: Option<u8>) -> String {
    let mut data = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], body: &[u8]| {
        data.extend((body.len() as u32).to_be_bytes());
        data.extend(kind);
        data.extend(body);
        data.extend([0; 4]);
    };
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend(height.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    if let Some(orientation) = exif_orientation {
        let mut exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0".to_vec();
        exif.extend([orientation, 0, 0, 0, 0, 0, 0]);
        chunk(b"eXIf", &exif);
    }
    chunk(b"IEND", &[]);
    format!("data:image/png;base64,{}", BASE64_STANDARD.encode(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32, exif_orientation: Option<u8>) -> String {
        png_data_url(width, height, exif_orientation)
    }

    #[test]
    fn sizes_are_the_stored_size_with_any_orientation() {
        let sources = [
            png(3, 2, None),
            png(640, 480, None),
            png(640, 480, Some(1)),
            png(640, 480, Some(6)),
            png(50, 7, Some(3)),
        ];
        assert_eq!(
            image_sizes(&sources).unwrap(),
            vec![
                json!([3, 2]),
                json!([640, 480]),
                json!([640, 480]),
                json!([640, 480, 6]),
                json!([50, 7, 3]),
            ]
        );
    }

    #[test]
    fn other_sources_fall_back_with_their_reason() {
        for (source, outcome) in [
            ("https://example.com/a.png", DecodeImageSizes::NotInline),
            ("file:///a.png", DecodeImageSizes::NotInline),
            ("data:image/png,raw", DecodeImageSizes::UnreadableHeader),
            (
                "data:image/png;base64,***",
                DecodeImageSizes::UnreadableHeader,
            ),
            (
                "data:image/png;base64,AAAA",
                DecodeImageSizes::UnreadableHeader,
            ),
            ("data:image/png;base64", DecodeImageSizes::UnreadableHeader),
        ] {
            let sources = [png(4, 4, None), source.to_owned()];
            assert_eq!(image_sizes(&sources), Err(outcome), "{source}");
        }
    }

    #[test]
    fn decode_body_replaces_each_image_url_and_adds_the_sizes() {
        let body = Bytes::from(
            json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": "a"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high", "max_long_side_pixel": 448}}
                    ]},
                    {"role": "assistant", "content": "b"},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBBB"}}
                    ]}
                ],
                "input_ids": [1, 2, 3],
                "bootstrap_room": 7
            })
            .to_string(),
        );
        let decode = decode_body(&body, &[json!([3, 2]), json!([640, 480, 6])])
            .unwrap()
            .unwrap();
        assert_eq!(
            std::str::from_utf8(&decode).unwrap(),
            concat!(
                r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a"},"#,
                r#"{"type":"image_url","image_url":{"url":"data:,","detail":"high","max_long_side_pixel":448}}]},"#,
                r#"{"role":"assistant","content":"b"},"#,
                r#"{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}],"#,
                r#""input_ids":[1,2,3],"bootstrap_room":7,"image_sizes":[[3,2],[640,480,6]]}"#
            )
        );
        assert_eq!(decode_body(&body, &[json!([3, 2])]).unwrap(), None);
    }
}
