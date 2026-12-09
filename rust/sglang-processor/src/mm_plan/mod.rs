#[cfg(feature = "mm")]
mod dynamo;
mod fetch_policy;
mod minimax_m31;
mod probe;

use serde::Deserialize;

#[cfg(feature = "mm")]
pub use dynamo::DynamoImageSpec;
pub use fetch_policy::{MediaFetchLimits, is_public_address};
pub use minimax_m31::MinimaxM31ImageSpec;
pub use probe::{ImageSize, probe_image_size};

use crate::ProcessorError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct ImageOptions {
    #[serde(default)]
    pub max_long_side_pixel: Option<i64>,
}

#[derive(Clone, Copy, Debug)]
pub struct ImageInput<'a> {
    pub bytes: &'a [u8],
    pub options: ImageOptions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub size: ImageSize,
    pub num_tokens: u32,
    pub grid: Option<ImageGrid>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGrid {
    pub resized: ImageSize,
    pub thw: [u32; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedImage {
    pub plan: ImagePlan,
    pub offset: (u32, u32),
    pub digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedRequest {
    pub input_ids: Vec<i32>,
    pub images: Vec<PlannedImage>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImagePlanSpec {
    MinimaxM31(MinimaxM31ImageSpec),
    #[cfg(feature = "mm")]
    QwenVl(DynamoImageSpec),
    #[cfg(feature = "mm")]
    Glm5Next(DynamoImageSpec),
}

impl ImagePlanSpec {
    pub fn from_json(value: &serde_json::Value) -> Result<Self, ProcessorError> {
        let spec_error =
            |error: String| ProcessorError::Internal(format!("image plan spec: {error}"));
        match value.get("family").and_then(serde_json::Value::as_str) {
            Some("minimax_m31") => {
                let mut fields = value.clone();
                if let Some(fields) = fields.as_object_mut() {
                    fields.remove("family");
                }
                MinimaxM31ImageSpec::deserialize(fields)
                    .map(Self::MinimaxM31)
                    .map_err(|error| spec_error(error.to_string()))
            }
            #[cfg(feature = "mm")]
            Some("qwen_vl") => DynamoImageSpec::qwen_vl(value).map(Self::QwenVl),
            #[cfg(feature = "mm")]
            Some("glm5_next") => DynamoImageSpec::glm5_next(value).map(Self::Glm5Next),
            Some(family) => Err(spec_error(format!("unknown family {family:?}"))),
            None => Err(spec_error("missing family".into())),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlanner {
    spec: ImagePlanSpec,
}

impl ImagePlanner {
    pub fn new(spec: ImagePlanSpec) -> Result<Self, ProcessorError> {
        match &spec {
            ImagePlanSpec::MinimaxM31(minimax) => minimax.validate()?,
            #[cfg(feature = "mm")]
            ImagePlanSpec::QwenVl(_) | ImagePlanSpec::Glm5Next(_) => {}
        }
        Ok(Self { spec })
    }

    pub fn from_json(value: &serde_json::Value) -> Result<Self, ProcessorError> {
        Self::new(ImagePlanSpec::from_json(value)?)
    }

    pub fn spec(&self) -> &ImagePlanSpec {
        &self.spec
    }

    pub fn plan_request(
        &self,
        input_ids: &[i32],
        images: &[ImageInput<'_>],
    ) -> Result<PlannedRequest, ProcessorError> {
        match &self.spec {
            ImagePlanSpec::MinimaxM31(spec) => spec.plan_request(input_ids, images),
            #[cfg(feature = "mm")]
            ImagePlanSpec::QwenVl(spec) | ImagePlanSpec::Glm5Next(spec) => {
                spec.plan_request(input_ids, images)
            }
        }
    }
}

pub fn content_digest(bytes: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(bytes).to_hex())
}

struct Expanded {
    input_ids: Vec<i32>,
    offsets: Vec<(u32, u32)>,
}

struct WrappedImageTokens {
    start: i32,
    image: i32,
    end: i32,
}

impl WrappedImageTokens {
    fn expand(&self, input_ids: &[i32], plans: &[ImagePlan]) -> Result<Expanded, ProcessorError> {
        let added: usize = plans.iter().map(|plan| plan.num_tokens as usize + 2).sum();
        let mut output = Vec::with_capacity(input_ids.len() + added);
        let mut offsets = Vec::with_capacity(plans.len());
        let mut plans = plans.iter();
        for &token in input_ids {
            if token == self.start {
                return Err("Expanded media tokens do not match the processed media".into());
            }
            if token != self.image {
                output.push(token);
                continue;
            }
            let plan = plans
                .next()
                .ok_or("More media placeholders than supplied media")?;
            let first = u32::try_from(output.len() + 1)
                .map_err(|_| ProcessorError::InvalidRequest("prompt is too long".into()))?;
            output.push(self.start);
            output.resize(output.len() + plan.num_tokens as usize, self.image);
            output.push(self.end);
            offsets.push((first, first + plan.num_tokens - 1));
        }
        if plans.next().is_some() {
            return Err("Supplied media is missing a matching placeholder".into());
        }
        Ok(Expanded {
            input_ids: output,
            offsets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend(13u32.to_be_bytes());
        bytes.extend(b"IHDR");
        bytes.extend(width.to_be_bytes());
        bytes.extend(height.to_be_bytes());
        bytes.extend([8, 2, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    }

    fn published() -> serde_json::Value {
        json!({
            "family": "minimax_m31",
            "image_token_id": 200025,
            "image_start_token_id": 200024,
            "image_end_token_id": 200026,
            "patch_size": 14,
            "merge_size": 2,
            "default_long_side": 2016
        })
    }

    #[test]
    fn published_minimax_spec_expands_placeholders() {
        let planner = ImagePlanner::from_json(&published()).unwrap();
        let image = png(448, 448);
        let images = [ImageInput {
            bytes: &image,
            options: ImageOptions::default(),
        }];
        let planned = planner.plan_request(&[1, 200025, 2], &images).unwrap();
        let mut want = vec![1, 200024];
        want.extend(std::iter::repeat_n(200025, 256));
        want.extend([200026, 2]);
        assert_eq!(planned.input_ids, want);
        assert_eq!(planned.images[0].plan.grid.unwrap().thw, [1, 32, 32]);
        assert_eq!(planned.images[0].offset, (2, 257));
    }

    #[test]
    fn specs_the_planner_does_not_mirror_are_errors() {
        let mut unknown_family = published();
        unknown_family["family"] = json!("deepseek_v41");
        let mut no_family = published();
        no_family.as_object_mut().unwrap().remove("family");
        let mut unknown_field = published();
        unknown_field["max_long_side"] = json!(1024);
        let mut max_pixels = published();
        max_pixels["max_pixels"] = json!(1_003_520);
        let mut zero_factor = published();
        zero_factor["merge_size"] = json!(0);
        for spec in [
            unknown_family,
            no_family,
            unknown_field,
            max_pixels,
            zero_factor,
            json!(null),
        ] {
            assert!(ImagePlanner::from_json(&spec).is_err(), "{spec}");
        }
    }
}
