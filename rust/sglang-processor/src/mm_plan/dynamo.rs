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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::tests::{dynamo_planner, jpeg, png};
    use super::super::{ImageInput, ImageOptions, ImagePlanSpec, ImagePlanner};
    use super::*;

    fn build(spec: &Value) -> Result<ImagePlanner, ProcessorError> {
        dynamo_planner(spec, ImageSizePolicy::ExifOriented)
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

    fn deepseek() -> Value {
        json!({
            "family": "deepseek_v41",
            "image_token_id": 129264,
            "vision_patch_size": 14,
            "vision_downsample_ratio": 3,
            "vision_min_pixels": 295936,
            "vision_max_n_token": 1024,
            "vision_max_wh_ratio": null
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
        let ImagePlanSpec::Dynamo(spec) = planner.spec() else {
            panic!("not a dynamo spec");
        };
        spec.plan_image(ImageSize { height, width })
            .map(|plan| plan.num_tokens)
    }

    #[test]
    fn qwen_counts_match_the_sweep() {
        let planner = build(&qwen(248056)).unwrap();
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
        let qwen3_vl = build(&qwen(151655)).unwrap();
        assert_eq!(tokens(&qwen3_vl, 1024, 768).unwrap(), 768);
    }

    #[test]
    fn glm_counts_match_the_sweep() {
        let planner = build(&glm()).unwrap();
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
        let qwen = build(&qwen(248056)).unwrap();
        for (width, height) in [(201, 1), (1, 256), (65535, 1)] {
            assert!(tokens(&qwen, width, height).is_err(), "{width}x{height}");
        }
        let glm = build(&glm()).unwrap();
        for planner in [&qwen, &glm] {
            assert!(tokens(planner, 13377, 13377).is_ok());
            assert!(tokens(planner, 13378, 13378).is_err());
            assert!(tokens(planner, 65535, 65535).is_err());
        }
    }

    #[test]
    fn qwen_expands_adjacent_images() {
        let planner = build(&qwen(248056)).unwrap();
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
        let planner = build(&glm()).unwrap();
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
        let glm = build(&glm()).unwrap();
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

        let qwen = build(&qwen(248056)).unwrap();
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
        let qwen = build(&qwen(248056)).unwrap();
        let glm = build(&glm()).unwrap();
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
    fn checkpoint_specs_build() {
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
        for spec in [glm(), qwen(151655), qwen(248056), qwen25, deepseek()] {
            let planner = build(&spec).unwrap_or_else(|error| panic!("{spec}: {error}"));
            let ImagePlanSpec::Dynamo(dynamo) = planner.spec() else {
                panic!("{spec}");
            };
            assert_eq!(dynamo.spec()["family"], spec["family"]);
            assert_eq!(planner.image_token_id(), spec["image_token_id"]);
        }
    }

    #[test]
    fn specs_the_planner_cannot_build_are_errors() {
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
            pixel_spec,
            zero_patch,
            missing,
            float_size,
            bad_bounds,
            json!({"family": "kimi_k3"}),
            json!({"family": "pixtral"}),
        ] {
            assert!(build(&spec).is_err(), "{spec}");
        }
        assert_eq!(build(&glm()).unwrap(), build(&glm()).unwrap());
        assert_ne!(build(&qwen(248056)).unwrap(), build(&qwen(151655)).unwrap());
    }

    #[test]
    fn deepseek_counts_match_the_sweep() {
        let planner = build(&deepseek()).unwrap();
        for (width, height, want) in [
            (1, 1, 184),
            (1, 3, 209),
            (1, 200, 370),
            (200, 1, 187),
            (9, 47, 212),
            (127, 34, 191),
            (448, 448, 184),
            (671, 449, 189),
            (1344, 669, 530),
            (83, 2449, 286),
            (16, 7233, 554),
            (5841, 141, 566),
            (12994, 9, 496),
            (1344, 4773, 971),
            (4773, 1344, 930),
            (8192, 8192, 994),
            (65535, 1, 1024),
        ] {
            assert_eq!(
                tokens(&planner, width, height).unwrap(),
                want,
                "{width}x{height}"
            );
        }
        for (width, height) in [(1, 65535), (13378, 13378), (65535, 65535)] {
            assert!(tokens(&planner, width, height).is_err(), "{width}x{height}");
        }
        assert!(tokens(&planner, 13377, 13377).is_ok());
    }

    #[test]
    fn deepseek_expands_adjacent_images_into_one_run() {
        let planner = build(&deepseek()).unwrap();
        let images = [png(448, 448), png(1344, 669)];
        let prompt = [18948, 28, 129264, 129264, 39843, 16];
        let planned = planner.plan_request(&prompt, &inputs(&images)).unwrap();
        let want = [vec![18948, 28], vec![129264; 714], vec![39843, 16]].concat();
        assert_eq!(planned.input_ids, want);
        let offsets: Vec<_> = planned.images.iter().map(|image| image.offset).collect();
        assert_eq!(offsets, [(2, 185), (186, 715)]);
        let counts: Vec<_> = planned
            .images
            .iter()
            .map(|image| image.plan.num_tokens)
            .collect();
        assert_eq!(counts, [184, 530]);
        assert_eq!(planned.images[1].digest, content_digest(&images[1]));
    }

    #[test]
    fn deepseek_plans_the_oriented_size() {
        let planner = build(&deepseek()).unwrap();
        let prompt = [18948, 129264, 16];
        let planned = planner
            .plan_request(&prompt, &inputs(&[jpeg(4773, 1344, 6)]))
            .unwrap();
        assert_eq!(
            planned.images[0].plan.size,
            ImageSize {
                height: 4773,
                width: 1344
            }
        );
        assert_eq!(planned.images[0].plan.num_tokens, 971);
        assert_eq!(planned.input_ids.len(), 2 + 971);
        let planned = planner
            .plan_request(&prompt, &inputs(&[jpeg(4773, 1344, 1)]))
            .unwrap();
        assert_eq!(planned.images[0].plan.num_tokens, 930);
    }

    #[test]
    fn deepseek_requests_the_planner_refuses() {
        let planner = build(&deepseek()).unwrap();
        let one = [png(448, 448)];
        assert!(
            planner
                .plan_request(&[1, 129264, 129264, 2], &inputs(&one))
                .is_err()
        );
        assert!(
            planner
                .plan_request(&[1, 129264, 2], &inputs(&[png(448, 448), png(448, 448)]))
                .is_err()
        );
        assert!(planner.plan_request(&[1, 2], &inputs(&one)).is_err());
        assert!(
            planner
                .plan_request(&[1, 129264, 2], &inputs(&[png(1, 65535)]))
                .is_err()
        );
        let resized = [ImageInput {
            bytes: &one[0],
            options: ImageOptions {
                max_long_side_pixel: Some(448),
            },
        }];
        assert!(planner.plan_request(&[1, 129264], &resized).is_err());
    }

    #[test]
    fn deepseek_specs_resolve_through_dynamo() {
        let mut ratio = deepseek();
        ratio["vision_max_wh_ratio"] = json!(200);
        for spec in [deepseek(), ratio] {
            build(&spec).unwrap_or_else(|error| panic!("{spec}: {error}"));
        }
        let mut no_ratio = deepseek();
        no_ratio
            .as_object_mut()
            .unwrap()
            .remove("vision_max_wh_ratio");
        let mut alias = deepseek();
        let patch = alias.as_object_mut().unwrap().remove("vision_patch_size");
        alias["patch_size"] = patch.unwrap();
        for spec in [no_ratio, alias] {
            assert_eq!(build(&spec).unwrap(), build(&deepseek()).unwrap(), "{spec}");
        }
        let mut missing = deepseek();
        missing.as_object_mut().unwrap().remove("vision_min_pixels");
        let mut zero_ratio = deepseek();
        zero_ratio["vision_max_wh_ratio"] = json!(0);
        let mut small_budget = deepseek();
        small_budget["vision_max_n_token"] = json!(3);
        let mut negative_id = deepseek();
        negative_id["image_token_id"] = json!(-1);
        let mut float_patch = deepseek();
        float_patch["vision_patch_size"] = json!(14.5);
        for spec in [missing, zero_ratio, small_budget, negative_id, float_patch] {
            assert!(build(&spec).is_err(), "{spec}");
        }
        let mut other_ratio = deepseek();
        other_ratio["vision_max_wh_ratio"] = json!(10.0);
        assert_ne!(build(&deepseek()).unwrap(), build(&other_ratio).unwrap());
    }

    #[test]
    fn layout_follows_what_the_family_implements() {
        for (spec, layout) in [
            (qwen(248056), Layout::ByPlaceholder),
            (glm(), Layout::FromMetadata),
            (deepseek(), Layout::FromMetadata),
        ] {
            let ImagePlanSpec::Dynamo(dynamo) = build(&spec).unwrap().spec().clone() else {
                panic!("{spec}");
            };
            assert_eq!(dynamo.layout, layout, "{spec}");
            assert_eq!(dynamo.family(), spec["family"]);
        }
    }

    #[test]
    fn stored_size_policy_skips_the_exif_orientation() {
        let rotated = [jpeg(4773, 1344, 6)];
        let prompt = [154830, 154854, 154831];
        let stored = dynamo_planner(&glm(), ImageSizePolicy::Stored).unwrap();
        let planned = stored.plan_request(&prompt, &inputs(&rotated)).unwrap();
        assert_eq!(
            planned.images[0].plan.size,
            ImageSize {
                height: 1344,
                width: 4773
            }
        );
        assert_eq!(planned.images[0].plan.num_tokens, 7849);
        let oriented = build(&glm()).unwrap();
        let planned = oriented.plan_request(&prompt, &inputs(&rotated)).unwrap();
        assert_eq!(planned.images[0].plan.num_tokens, 7896);
    }
}
