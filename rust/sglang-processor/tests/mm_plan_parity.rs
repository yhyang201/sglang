use std::path::{Path, PathBuf};

use serde_json::Value;
use sglang_processor::mm_plan::{
    ImageInput, ImageOptions, ImageSize, MinimaxM31ImageSpec, PlannedRequest,
};
use sha2::{Digest, Sha256};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_plan_parity")
}

fn load_fixture() -> Value {
    let path = fixtures().join("minimax-m3.1-flash.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn spec(fixture: &Value) -> MinimaxM31ImageSpec {
    serde_json::from_value(fixture["spec"].clone()).unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn describe(planned: &PlannedRequest) -> Value {
    let bytes: Vec<u8> = planned
        .input_ids
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .collect();
    serde_json::json!({
        "input_ids_sha256": hex(&Sha256::digest(&bytes)),
        "num_input_ids": planned.input_ids.len(),
        "offsets": planned.images.iter().map(|image| [image.offset.0, image.offset.1]).collect::<Vec<_>>(),
        "image_grid_thw": planned.images.iter().map(|image| image.plan.grid_thw).collect::<Vec<_>>(),
        "digests": planned.images.iter().map(|image| image.digest.clone()).collect::<Vec<_>>(),
    })
}

fn check_case(spec: &MinimaxM31ImageSpec, case: &Value) -> Result<(), String> {
    let bytes: Vec<Vec<u8>> = case["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| std::fs::read(fixtures().join("images").join(name.as_str().unwrap())).unwrap())
        .collect();
    let images: Vec<ImageInput<'_>> = bytes
        .iter()
        .zip(case["limits"].as_array().unwrap())
        .map(|(bytes, limit)| ImageInput {
            bytes,
            options: ImageOptions {
                max_long_side_pixel: limit.as_i64(),
            },
        })
        .collect();
    let input_ids: Vec<i32> = case["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();
    let result = spec.plan_request(&input_ids, &images);
    match (result, case.get("expected"), case["error"].as_str()) {
        (Ok(planned), Some(expected), _) => {
            let actual = describe(&planned);
            for key in [
                "input_ids_sha256",
                "num_input_ids",
                "offsets",
                "image_grid_thw",
                "digests",
            ] {
                if actual[key] != expected[key] {
                    return Err(format!(
                        "{key}: rust {} != python {}",
                        actual[key], expected[key]
                    ));
                }
            }
            Ok(())
        }
        (Err(_), None, Some(_)) => Ok(()),
        (Ok(planned), None, Some(error)) => Err(format!(
            "rust accepts ({} ids), python rejects: {error}",
            planned.input_ids.len()
        )),
        (Err(error), Some(_), _) => Err(format!("rust rejects, python accepts: {error}")),
        (_, None, None) => Err("fixture case has neither expected nor error".into()),
    }
}

#[test]
fn request_cases_match_sglang() {
    let fixture = load_fixture();
    let spec = spec(&fixture);
    let cases = fixture["cases"].as_array().unwrap();
    let mut accepted = 0;
    let mut rejected = 0;
    let mut failures = Vec::new();
    for case in cases {
        if case.get("expected").is_some() {
            accepted += 1;
        } else {
            rejected += 1;
        }
        if let Err(error) = check_case(&spec, case) {
            failures.push(format!("{}: {error}", case["name"]));
        }
    }
    eprintln!(
        "request cases: {} total, {accepted} accepted by python, {rejected} rejected by python, {} mismatches",
        cases.len(),
        failures.len()
    );
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn size_sweep_matches_sglang() {
    let fixture = load_fixture();
    let spec = spec(&fixture);
    let sides: Vec<u32> = fixture["sweep"]["sides"]
        .as_array()
        .unwrap()
        .iter()
        .map(|side| side.as_u64().unwrap() as u32)
        .collect();
    let mut failures = Vec::new();
    for case in fixture["sweep"]["limits"].as_array().unwrap() {
        let options = ImageOptions {
            max_long_side_pixel: case["limit"].as_i64(),
        };
        let mut hasher = Sha256::new();
        let mut rejected = 0u64;
        for &height in &sides {
            for &width in &sides {
                let planned = match spec.plan_image(ImageSize { height, width }, options) {
                    Ok(plan) => [plan.height, plan.width, plan.num_tokens],
                    Err(_) => {
                        rejected += 1;
                        [0, 0, 0]
                    }
                };
                for value in planned {
                    hasher.update(value.to_le_bytes());
                }
            }
        }
        let actual = serde_json::json!({
            "limit": case["limit"],
            "rejected": rejected,
            "sha256": hex(&hasher.finalize()),
        });
        if &actual != case {
            failures.push(format!("rust {actual} != python {case}"));
        }
    }
    eprintln!(
        "size sweep: {} sides, {} limits, {} mismatches",
        sides.len(),
        fixture["sweep"]["limits"].as_array().unwrap().len(),
        failures.len()
    );
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
