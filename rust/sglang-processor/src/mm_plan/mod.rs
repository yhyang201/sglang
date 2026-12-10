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

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend(13u32.to_be_bytes());
        bytes.extend(b"IHDR");
        bytes.extend(width.to_be_bytes());
        bytes.extend(height.to_be_bytes());
        bytes.extend([8, 2, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    }

    pub(super) fn jpeg(width: u16, height: u16, orientation: u16) -> Vec<u8> {
        let mut tiff = b"II*\0".to_vec();
        tiff.extend(8u32.to_le_bytes());
        tiff.extend(1u16.to_le_bytes());
        tiff.extend(0x0112u16.to_le_bytes());
        tiff.extend(3u16.to_le_bytes());
        tiff.extend(1u32.to_le_bytes());
        tiff.extend(orientation.to_le_bytes());
        tiff.extend([0, 0]);
        tiff.extend(0u32.to_le_bytes());
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend(tiff);
        let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xE1];
        bytes.extend((app1.len() as u16 + 2).to_be_bytes());
        bytes.extend(app1);
        bytes.extend([0xFF, 0xC0, 0, 17, 8]);
        bytes.extend(height.to_be_bytes());
        bytes.extend(width.to_be_bytes());
        bytes.extend([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        bytes.extend([0xFF, 0xD9]);
        bytes
    }

    pub(super) fn minimax_spec() -> MinimaxM31ImageSpec {
        MinimaxM31ImageSpec {
            image_token_id: 200025,
            image_start_token_id: 200024,
            image_end_token_id: 200026,
            patch_size: 14,
            merge_size: 2,
        }
    }

    pub(super) fn minimax_planner(image_size: ImageSizePolicy) -> ImagePlanner {
        ImagePlanner::new(ImagePlanSpec::MinimaxM31(minimax_spec()), image_size).unwrap()
    }

    #[cfg(feature = "mm")]
    pub(super) fn dynamo_planner(
        spec: &serde_json::Value,
        image_size: ImageSizePolicy,
    ) -> Result<ImagePlanner, ProcessorError> {
        let spec = dynamo_multimodal::registry::ProcessorSpec::try_from(spec.clone())
            .map_err(|error| ProcessorError::Internal(error.to_string()))?;
        ImagePlanner::new(
            ImagePlanSpec::Dynamo(DynamoImageSpec::new(spec)?),
            image_size,
        )
    }

    #[test]
    fn minimax_spec_expands_placeholders() {
        let planner = minimax_planner(ImageSizePolicy::ExifOriented);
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
    fn a_minimax_spec_without_a_factor_is_an_error() {
        for (patch_size, merge_size) in [(14, 0), (0, 2), (u32::MAX, 2)] {
            let spec = MinimaxM31ImageSpec {
                patch_size,
                merge_size,
                ..minimax_spec()
            };
            assert!(
                ImagePlanner::new(
                    ImagePlanSpec::MinimaxM31(spec),
                    ImageSizePolicy::ExifOriented
                )
                .is_err(),
                "{patch_size} {merge_size}"
            );
        }
    }

    #[test]
    fn minimax_plans_the_size_the_policy_selects() {
        let rotated = jpeg(448, 224, 6);
        let images = [ImageInput {
            bytes: &rotated,
            options: ImageOptions::default(),
        }];
        for (policy, height, width) in [
            (ImageSizePolicy::ExifOriented, 448, 224),
            (ImageSizePolicy::Stored, 224, 448),
        ] {
            let planner = minimax_planner(policy);
            assert_eq!(planner.image_size(), policy);
            assert_eq!(planner.image_token_id(), 200025);
            let planned = planner.plan_request(&[200025], &images).unwrap();
            assert_eq!(planned.images[0].plan.size, ImageSize { height, width });
            assert_eq!(planned.images[0].plan.num_tokens, 128);
        }
    }
}
