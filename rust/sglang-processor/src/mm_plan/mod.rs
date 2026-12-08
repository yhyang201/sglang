mod minimax_m31;
mod probe;

use serde::Deserialize;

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
    pub height: u32,
    pub width: u32,
    pub grid_thw: [u32; 3],
    pub num_tokens: u32,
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
