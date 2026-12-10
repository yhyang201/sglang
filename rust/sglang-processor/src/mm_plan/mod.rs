#[cfg(all(feature = "render", feature = "tokenizer"))]
mod chat;
#[cfg(feature = "mm")]
mod dynamo;
mod fetch_policy;
mod minimax_m31;
mod probe;
mod resolve;

use serde::Deserialize;

#[cfg(all(feature = "render", feature = "tokenizer"))]
pub use chat::{
    ExpandedImageChat, ImageChat, ImageChatDecline, RenderedImageChat, check_image_chat,
    decode_data_url, is_inline_image_part,
};
#[cfg(feature = "mm")]
pub use dynamo::DynamoImageSpec;
pub use fetch_policy::{MediaFetchLimits, is_public_address};
pub use minimax_m31::MinimaxM31ImageSpec;
pub use probe::{ImageSize, probe_image_size, probe_stored_image_size};
pub use resolve::{ImageFamily, ModelConfigs};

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
pub enum ImageSizePolicy {
    ExifOriented,
    Stored,
}

impl ImageSizePolicy {
    pub fn probe(self, bytes: &[u8]) -> Result<ImageSize, ProcessorError> {
        match self {
            Self::ExifOriented => probe_image_size(bytes),
            Self::Stored => probe_stored_image_size(bytes),
        }
    }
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
    Dynamo(DynamoImageSpec),
}

impl ImagePlanSpec {
    pub fn image_token_id(&self) -> i32 {
        match self {
            Self::MinimaxM31(spec) => spec.image_token_id,
            #[cfg(feature = "mm")]
            Self::Dynamo(spec) => spec.image_token_id(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlanner {
    spec: ImagePlanSpec,
    image_size: ImageSizePolicy,
}

impl ImagePlanner {
    pub fn new(spec: ImagePlanSpec, image_size: ImageSizePolicy) -> Result<Self, ProcessorError> {
        match &spec {
            ImagePlanSpec::MinimaxM31(minimax) => minimax.validate()?,
            #[cfg(feature = "mm")]
            ImagePlanSpec::Dynamo(_) => {}
        }
        Ok(Self { spec, image_size })
    }

    pub fn spec(&self) -> &ImagePlanSpec {
        &self.spec
    }

    pub fn image_size(&self) -> ImageSizePolicy {
        self.image_size
    }

    pub fn image_token_id(&self) -> i32 {
        self.spec.image_token_id()
    }

    pub fn plan_request(
        &self,
        input_ids: &[i32],
        images: &[ImageInput<'_>],
    ) -> Result<PlannedRequest, ProcessorError> {
        match &self.spec {
            ImagePlanSpec::MinimaxM31(spec) => {
                spec.plan_request(input_ids, images, self.image_size)
            }
            #[cfg(feature = "mm")]
            ImagePlanSpec::Dynamo(spec) => spec.plan_request(input_ids, images, self.image_size),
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
