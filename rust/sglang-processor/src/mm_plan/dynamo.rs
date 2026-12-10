use std::fmt;
use std::sync::Arc;

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::processor::{MediaMetadata, MmFamilyProcessor};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor};
use dynamo_multimodal::token_layout::{apply_layout, layout_by_placeholder};
use serde_json::{Value, json};

use super::{
    ImageInput, ImagePlan, ImageSize, ImageSizePolicy, PlannedImage, PlannedRequest, content_digest,
};
use crate::ProcessorError;

const PIL_DECOMPRESSION_BOMB_PIXELS: u64 = 2 * 89_478_485;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    ByPlaceholder,
    FromMetadata,
}

#[derive(Clone)]
pub struct DynamoImageSpec {
    spec: Value,
    family: &'static str,
    image_token_id: i32,
    layout: Layout,
    processor: Arc<dyn MmFamilyProcessor>,
}

impl fmt::Debug for DynamoImageSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DynamoImageSpec")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl PartialEq for DynamoImageSpec {
    fn eq(&self, other: &Self) -> bool {
        self.spec == other.spec
    }
}

impl Eq for DynamoImageSpec {}

fn spec_error(family: &str, message: impl fmt::Display) -> ProcessorError {
    ProcessorError::Internal(format!("{family} plan spec: {message}"))
}

fn mm_error(error: MmError) -> ProcessorError {
    match error {
        MmError::Internal { .. } => ProcessorError::Internal(error.to_string()),
        _ => ProcessorError::InvalidRequest(error.to_string()),
    }
}

fn image_spec(
    spec: ProcessorSpec,
) -> Result<(&'static str, i32, Value, ProcessorSpec), ProcessorError> {
    match spec {
        ProcessorSpec::QwenVl(mut qwen) => {
            qwen.video = None;
            let resample = match qwen.resample {
                Resampler::AtenU8 => "aten_u8",
                Resampler::Pil => "pil",
            };
            let canonical = json!({
                "family": "qwen_vl",
                "image_token_id": qwen.image_token_id,
                "patch_size": qwen.patch_size,
                "merge_size": qwen.merge_size,
                "temporal_patch_size": qwen.temporal_patch_size,
                "min_pixels": qwen.min_pixels,
                "max_pixels": qwen.max_pixels,
                "image_mean": qwen.image_mean,
                "image_std": qwen.image_std,
                "resample": resample,
            });
            Ok((
                "qwen_vl",
                qwen.image_token_id,
                canonical,
                ProcessorSpec::QwenVl(qwen),
            ))
        }
        ProcessorSpec::Glm5Next(mut glm) => {
            glm.video = None;
            let geometry = &glm.geometry;
            let canonical = json!({
                "family": "glm5_next",
                "image_token_id": glm.image_token_id,
                "video_token_id": glm.video_token_id,
                "patch_size": geometry.patch_size,
                "merge_size": geometry.merge_size,
                "temporal_patch_size": geometry.temporal_patch_size,
                "patch_expand_factor": geometry.patch_expand_factor,
                "min_image_tokens": geometry.min_image_tokens,
                "max_image_tokens": geometry.max_image_tokens,
            });
            Ok((
                "glm5_next",
                glm.image_token_id,
                canonical,
                ProcessorSpec::Glm5Next(glm),
            ))
        }
        ProcessorSpec::DeepseekV41(deepseek) => {
            let geometry = &deepseek.geometry;
            let canonical = json!({
                "family": "deepseek_v41",
                "image_token_id": deepseek.image_token_id,
                "vision_patch_size": geometry.vision_patch_size,
                "vision_downsample_ratio": geometry.vision_downsample_ratio,
                "vision_min_pixels": geometry.vision_min_pixels,
                "vision_max_n_token": geometry.vision_max_n_token,
                "vision_max_wh_ratio": geometry.vision_max_wh_ratio,
            });
            Ok((
                "deepseek_v41",
                deepseek.image_token_id,
                canonical,
                ProcessorSpec::DeepseekV41(deepseek),
            ))
        }
        _ => Err(spec_error("image", "not a family the planner expands")),
    }
}

impl DynamoImageSpec {
    pub fn new(spec: ProcessorSpec) -> Result<Self, ProcessorError> {
        let (family, image_token_id, spec, processor_spec) = image_spec(spec)?;
        let processor: Arc<dyn MmFamilyProcessor> = build_processor(processor_spec)
            .map_err(|error| spec_error(family, error))?
            .into();
        let layout = match processor.layout_from_metadata(&[], &[]) {
            Err(MmError::Unsupported { .. }) => Layout::ByPlaceholder,
            _ => Layout::FromMetadata,
        };
        Ok(Self {
            spec,
            family,
            image_token_id,
            layout,
            processor,
        })
    }

    pub fn spec(&self) -> &Value {
        &self.spec
    }

    pub fn family(&self) -> &'static str {
        self.family
    }

    pub fn image_token_id(&self) -> i32 {
        self.image_token_id
    }

    pub fn plan_image(&self, size: ImageSize) -> Result<ImagePlan, ProcessorError> {
        let pixels = u64::from(size.width) * u64::from(size.height);
        if pixels > PIL_DECOMPRESSION_BOMB_PIXELS {
            return Err(ProcessorError::InvalidRequest(format!(
                "image pixels exceed {PIL_DECOMPRESSION_BOMB_PIXELS}, got {pixels} ({}x{})",
                size.width, size.height
            )));
        }
        let tokens = self
            .processor
            .num_media_tokens(&metadata(size))
            .map_err(mm_error)?;
        let num_tokens = u32::try_from(tokens).map_err(|_| {
            ProcessorError::InvalidRequest(format!("{}: image token count overflows", self.family))
        })?;
        Ok(ImagePlan {
            size,
            num_tokens,
            grid: None,
        })
    }

    pub fn plan_request(
        &self,
        input_ids: &[i32],
        images: &[ImageInput<'_>],
        image_size: ImageSizePolicy,
    ) -> Result<PlannedRequest, ProcessorError> {
        if images
            .iter()
            .any(|image| image.options.max_long_side_pixel.is_some())
        {
            return Err(ProcessorError::InvalidRequest(format!(
                "{}: max_long_side_pixel is not supported",
                self.family
            )));
        }
        let plans = images
            .iter()
            .map(|image| self.plan_image(image_size.probe(image.bytes)?))
            .collect::<Result<Vec<_>, _>>()?;
        let counts: Vec<usize> = plans.iter().map(|plan| plan.num_tokens as usize).collect();
        let layout = match self.layout {
            Layout::ByPlaceholder => layout_by_placeholder(input_ids, self.image_token_id, &counts),
            Layout::FromMetadata => {
                let media: Vec<MediaMetadata> =
                    plans.iter().map(|plan| metadata(plan.size)).collect();
                self.processor.layout_from_metadata(input_ids, &media)
            }
        }
        .map_err(mm_error)?;
        let expanded = apply_layout(input_ids, &layout, &counts, usize::MAX).map_err(mm_error)?;
        if expanded.offsets.len() != plans.len() {
            return Err(ProcessorError::Internal(format!(
                "{}: {} expanded images for {} plans",
                self.family,
                expanded.offsets.len(),
                plans.len()
            )));
        }
        let images = plans
            .into_iter()
            .zip(expanded.offsets)
            .zip(images)
            .map(|((plan, offset), image)| PlannedImage {
                plan,
                offset,
                digest: content_digest(image.bytes),
            })
            .collect();
        Ok(PlannedRequest {
            input_ids: expanded.input_ids,
            images,
        })
    }
}

fn metadata(size: ImageSize) -> MediaMetadata {
    MediaMetadata::Image {
        width: size.width,
        height: size.height,
    }
}
