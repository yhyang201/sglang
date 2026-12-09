use std::fmt;
use std::sync::Arc;

use dynamo_multimodal::MmError;
use dynamo_multimodal::processor::{MediaMetadata, MmFamilyProcessor};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor};
use dynamo_multimodal::token_layout::{apply_layout, layout_by_placeholder};
use serde_json::Value;

use super::{
    ImageInput, ImagePlan, ImageSize, PlannedImage, PlannedRequest, content_digest,
    probe_image_size,
};
use crate::ProcessorError;

const PIL_DECOMPRESSION_BOMB_PIXELS: u64 = 2 * 89_478_485;

const QWEN_VL_KEYS: &[&str] = &[
    "family",
    "image_token_id",
    "patch_size",
    "merge_size",
    "temporal_patch_size",
    "min_pixels",
    "max_pixels",
    "image_mean",
    "image_std",
    "resample",
];

const GLM5_NEXT_KEYS: &[&str] = &[
    "family",
    "image_token_id",
    "video_token_id",
    "patch_size",
    "merge_size",
    "temporal_patch_size",
    "patch_expand_factor",
    "min_image_tokens",
    "max_image_tokens",
];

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

impl DynamoImageSpec {
    pub(super) fn qwen_vl(value: &Value) -> Result<Self, ProcessorError> {
        let family = "qwen_vl";
        let spec = resolve(family, value, QWEN_VL_KEYS)?;
        let ProcessorSpec::QwenVl(qwen) = &spec else {
            return Err(spec_error(family, "not a qwen_vl spec"));
        };
        let image_token_id = qwen.image_token_id;
        Self::build(family, value, spec, image_token_id, Layout::ByPlaceholder)
    }

    pub(super) fn glm5_next(value: &Value) -> Result<Self, ProcessorError> {
        let family = "glm5_next";
        let spec = resolve(family, value, GLM5_NEXT_KEYS)?;
        let ProcessorSpec::Glm5Next(glm) = &spec else {
            return Err(spec_error(family, "not a metadata-only glm5_next spec"));
        };
        let image_token_id = glm.image_token_id;
        Self::build(family, value, spec, image_token_id, Layout::FromMetadata)
    }

    fn build(
        family: &'static str,
        value: &Value,
        spec: ProcessorSpec,
        image_token_id: i32,
        layout: Layout,
    ) -> Result<Self, ProcessorError> {
        let processor = build_processor(spec).map_err(|error| spec_error(family, error))?;
        Ok(Self {
            spec: value.clone(),
            family,
            image_token_id,
            layout,
            processor: Arc::from(processor),
        })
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
            .map(|image| self.plan_image(probe_image_size(image.bytes)?))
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

fn resolve(family: &str, value: &Value, keys: &[&str]) -> Result<ProcessorSpec, ProcessorError> {
    let fields = value
        .as_object()
        .ok_or_else(|| spec_error(family, "not an object"))?;
    if let Some(key) = fields.keys().find(|key| !keys.contains(&key.as_str())) {
        return Err(spec_error(family, format!("unsupported key {key:?}")));
    }
    ProcessorSpec::try_from(value.clone()).map_err(|error| spec_error(family, error))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::{ImageInput, ImageOptions, ImagePlanSpec, ImagePlanner};
    use super::*;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend(13u32.to_be_bytes());
        bytes.extend(b"IHDR");
        bytes.extend(width.to_be_bytes());
        bytes.extend(height.to_be_bytes());
        bytes.extend([8, 2, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    }

    fn jpeg(width: u16, height: u16, orientation: u16) -> Vec<u8> {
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

    fn qwen(image_token_id: i32) -> Value {
        json!({
            "family": "qwen_vl",
            "image_token_id": image_token_id,
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "resample": "aten_u8"
        })
    }

    fn glm() -> Value {
        json!({
            "family": "glm5_next",
            "image_token_id": 154854,
            "video_token_id": 154855,
            "patch_size": 14,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "patch_expand_factor": 1,
            "min_image_tokens": 16,
            "max_image_tokens": 8000
        })
    }

    fn inputs(images: &[Vec<u8>]) -> Vec<ImageInput<'_>> {
        images
            .iter()
            .map(|bytes| ImageInput {
                bytes,
                options: ImageOptions::default(),
            })
            .collect()
    }

    fn tokens(planner: &ImagePlanner, width: u32, height: u32) -> Result<u32, ProcessorError> {
        let (ImagePlanSpec::QwenVl(spec) | ImagePlanSpec::Glm5Next(spec)) = planner.spec() else {
            panic!("not a dynamo spec");
        };
        spec.plan_image(ImageSize { height, width })
            .map(|plan| plan.num_tokens)
    }

    #[test]
    fn qwen_counts_match_the_sweep() {
        let planner = ImagePlanner::from_json(&qwen(248056)).unwrap();
        for (width, height, want) in [
            (1, 1, 64),
            (1, 2, 72),
            (200, 1, 114),
            (1024, 768, 768),
            (1359, 671, 882),
            (112, 8092, 1012),
            (6256, 192, 1176),
            (6947, 472, 3255),
            (7487, 7568, 16256),
            (8192, 8192, 16384),
        ] {
            assert_eq!(
                tokens(&planner, width, height).unwrap(),
                want,
                "{width}x{height}"
            );
        }
        let qwen3_vl = ImagePlanner::from_json(&qwen(151655)).unwrap();
        assert_eq!(tokens(&qwen3_vl, 1024, 768).unwrap(), 768);
    }

    #[test]
    fn glm_counts_match_the_sweep() {
        let planner = ImagePlanner::from_json(&glm()).unwrap();
        for (width, height, want) in [
            (1, 1, 16),
            (1, 2, 18),
            (201, 1, 57),
            (448, 448, 256),
            (149, 7568, 1626),
            (7504, 335, 3216),
            (6947, 472, 4233),
            (1344, 4773, 7896),
            (4773, 1344, 7849),
            (8192, 8192, 7921),
            (65535, 1, 2341),
        ] {
            assert_eq!(
                tokens(&planner, width, height).unwrap(),
                want,
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn refused_sizes() {
        let qwen = ImagePlanner::from_json(&qwen(248056)).unwrap();
        for (width, height) in [(201, 1), (1, 256), (65535, 1)] {
            assert!(tokens(&qwen, width, height).is_err(), "{width}x{height}");
        }
        let glm = ImagePlanner::from_json(&glm()).unwrap();
        for planner in [&qwen, &glm] {
            assert!(tokens(planner, 13377, 13377).is_ok());
            assert!(tokens(planner, 13378, 13378).is_err());
            assert!(tokens(planner, 65535, 65535).is_err());
        }
    }

    #[test]
    fn qwen_expands_adjacent_images() {
        let planner = ImagePlanner::from_json(&qwen(248056)).unwrap();
        let images = [png(1359, 671), png(1024, 768)];
        let prompt = [
            10071, 25, 248053, 248056, 248054, 248053, 248056, 248054, 58737, 13,
        ];
        let planned = planner.plan_request(&prompt, &inputs(&images)).unwrap();
        let want = [
            vec![10071, 25, 248053],
            vec![248056; 882],
            vec![248054, 248053],
            vec![248056; 768],
            vec![248054, 58737, 13],
        ]
        .concat();
        assert_eq!(planned.input_ids, want);
        let offsets: Vec<_> = planned.images.iter().map(|image| image.offset).collect();
        assert_eq!(offsets, [(3, 884), (887, 1654)]);
        assert_eq!(
            planned.images[0].plan.size,
            ImageSize {
                height: 671,
                width: 1359
            }
        );
        assert_eq!(planned.images[0].plan.grid, None);
        assert_eq!(planned.images[1].digest, content_digest(&images[1]));
    }

    #[test]
    fn glm_expands_adjacent_images() {
        let planner = ImagePlanner::from_json(&glm()).unwrap();
        let images = [png(448, 448), png(448, 448)];
        let prompt = [
            10375, 25, 154830, 154854, 154831, 154830, 154854, 154831, 60359, 13,
        ];
        let planned = planner.plan_request(&prompt, &inputs(&images)).unwrap();
        assert_eq!(planned.input_ids.len(), 520);
        let offsets: Vec<_> = planned.images.iter().map(|image| image.offset).collect();
        assert_eq!(offsets, [(3, 258), (261, 516)]);
        assert_eq!(planned.input_ids[259..261], [154831, 154830]);
    }

    #[test]
    fn exif_orientation_sets_the_planned_size() {
        let glm = ImagePlanner::from_json(&glm()).unwrap();
        let prompt = [154830, 154854, 154831];
        let rotated = [jpeg(4773, 1344, 6)];
        let planned = glm.plan_request(&prompt, &inputs(&rotated)).unwrap();
        assert_eq!(planned.images[0].plan.num_tokens, 7896);
        assert_eq!(
            planned.images[0].plan.size,
            ImageSize {
                height: 4773,
                width: 1344
            }
        );
        let upright = [jpeg(4773, 1344, 1)];
        let planned = glm.plan_request(&prompt, &inputs(&upright)).unwrap();
        assert_eq!(planned.images[0].plan.num_tokens, 7849);

        let qwen = ImagePlanner::from_json(&qwen(248056)).unwrap();
        let planned = qwen
            .plan_request(&[248053, 248056, 248054], &inputs(&[jpeg(671, 1359, 8)]))
            .unwrap();
        assert_eq!(
            planned.images[0].plan.size,
            ImageSize {
                height: 671,
                width: 1359
            }
        );
        assert_eq!(planned.images[0].plan.num_tokens, 882);
    }

    #[test]
    fn requests_the_planner_refuses() {
        let qwen = ImagePlanner::from_json(&qwen(248056)).unwrap();
        let glm = ImagePlanner::from_json(&glm()).unwrap();
        let one = [png(448, 448)];
        let two = [png(448, 448), png(448, 448)];
        assert!(qwen.plan_request(&[1, 248056, 2], &inputs(&two)).is_err());
        assert!(
            qwen.plan_request(&[1, 248056, 248056, 2], &inputs(&one))
                .is_err()
        );
        assert!(
            qwen.plan_request(&[1, 248056], &inputs(&[png(201, 1)]))
                .is_err()
        );
        assert!(
            glm.plan_request(&[1, 154854, 154855], &inputs(&one))
                .is_err()
        );
        assert!(glm.plan_request(&[1, 2], &inputs(&one)).is_err());
        assert!(
            glm.plan_request(&[1, 154854], &inputs(&[b"GIF8".to_vec()]))
                .is_err()
        );
        let resized = [ImageInput {
            bytes: &one[0],
            options: ImageOptions {
                max_long_side_pixel: Some(448),
            },
        }];
        assert!(qwen.plan_request(&[1, 248056], &resized).is_err());
    }

    #[test]
    fn published_plans_parse() {
        let qwen25 = json!({
            "family": "qwen_vl",
            "image_token_id": 151655,
            "patch_size": 14,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "min_pixels": 3136,
            "max_pixels": 12845056,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "resample": "aten_u8"
        });
        let mut max_pixels = qwen(151655);
        max_pixels["max_pixels"] = json!(1003520);
        for spec in [glm(), qwen(151655), qwen(248056), qwen25, max_pixels] {
            ImagePlanner::from_json(&spec).unwrap_or_else(|error| panic!("{spec}: {error}"));
        }
    }

    #[test]
    fn specs_the_router_does_not_plan_are_errors() {
        let mut with_video = qwen(248056);
        with_video["video"] = json!({});
        let mut unknown_key = glm();
        unknown_key["max_pixels"] = json!(1_003_520);
        let mut pixel_spec = glm();
        pixel_spec["image_mean"] = json!([0.5, 0.5, 0.5]);
        let mut zero_patch = qwen(248056);
        zero_patch["patch_size"] = json!(0);
        let mut missing = glm();
        missing.as_object_mut().unwrap().remove("max_image_tokens");
        let mut float_size = qwen(248056);
        float_size["max_pixels"] = json!(1.5);
        let mut bad_bounds = qwen(248056);
        bad_bounds["min_pixels"] = json!(16777217);
        for spec in [
            with_video,
            unknown_key,
            pixel_spec,
            zero_patch,
            missing,
            float_size,
            bad_bounds,
            json!({"family": "kimi_k3"}),
        ] {
            assert!(ImagePlanner::from_json(&spec).is_err(), "{spec}");
        }
        assert_eq!(
            ImagePlanner::from_json(&glm()).unwrap(),
            ImagePlanner::from_json(&glm()).unwrap()
        );
        assert_ne!(
            ImagePlanner::from_json(&qwen(248056)).unwrap(),
            ImagePlanner::from_json(&qwen(151655)).unwrap()
        );
    }
}
