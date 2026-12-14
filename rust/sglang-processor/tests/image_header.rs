use std::path::Path;

use serde_json::Value;
use sglang_processor::{ImageHeader, read_image_header};

fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
        .collect()
}

#[test]
fn headers_read_as_pillow_opens_them() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/image_header/pillow.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let header = read_image_header(&bytes(case["data"].as_str().unwrap()));
        let expected = case["error"].is_null().then(|| ImageHeader {
            width: case["width"].as_u64().unwrap() as u32,
            height: case["height"].as_u64().unwrap() as u32,
            orientation: case["orientation"].as_u64().unwrap() as u8,
        });
        match case["unsupported"].as_bool() {
            Some(true) => assert_eq!(header, None, "{name}"),
            _ => assert_eq!(header, expected, "{name}"),
        }
    }
}
