use serde::Deserialize;

use super::{
    ImageGrid, ImageInput, ImageOptions, ImagePlan, ImageSize, PlannedImage, PlannedRequest,
    WrappedImageTokens, content_digest, probe_image_size,
};
use crate::ProcessorError;

const MAX_IMAGE_PIXELS: u64 = 12_845_056;
const MIN_SHORT_SIDE: u32 = 112;
const MIN_LONG_SIDE_PIXEL: i64 = 112;
const MAX_LONG_SIDE_PIXEL: i64 = 3584;
const MAX_ASPECT_RATIO: f64 = 200.0;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MinimaxM31ImageSpec {
    pub image_token_id: i32,
    pub image_start_token_id: i32,
    pub image_end_token_id: i32,
    pub patch_size: u32,
    pub merge_size: u32,
    pub default_long_side: u32,
    #[serde(default)]
    pub max_pixels: Option<u64>,
}

fn aligned_size(
    size: ImageSize,
    factor: u32,
    max_long_side_pixel: u32,
) -> Result<ImageSize, ProcessorError> {
    let long = size.height.max(size.width);
    let short = size.height.min(size.width);
    let ratio = f64::from(long) / f64::from(short);
    if ratio > MAX_ASPECT_RATIO {
        return Err(ProcessorError::InvalidRequest(format!(
            "media aspect ratio must be <= {MAX_ASPECT_RATIO}, got {ratio:.1}"
        )));
    }
    let cap = max_long_side_pixel - max_long_side_pixel % factor;
    let beta = if long > cap {
        f64::from(cap) / f64::from(long)
    } else if short < MIN_SHORT_SIDE {
        (f64::from(MIN_SHORT_SIDE) / f64::from(short)).min(f64::from(cap) / f64::from(long))
    } else {
        1.0
    };
    let align = |side: u32| {
        let steps = (f64::from(side) * beta / f64::from(factor)).round_ties_even() as u32;
        (steps * factor).max(factor)
    };
    Ok(ImageSize {
        height: align(size.height),
        width: align(size.width),
    })
}

impl MinimaxM31ImageSpec {
    pub(super) fn validate(&self) -> Result<(), ProcessorError> {
        self.factor()?;
        if self.max_pixels.is_some() {
            return Err(ProcessorError::Internal(
                "minimax_m31 plan: a server image max_pixels is not supported".into(),
            ));
        }
        Ok(())
    }

    fn factor(&self) -> Result<u32, ProcessorError> {
        match self.patch_size.checked_mul(self.merge_size) {
            Some(factor) if factor > 0 => Ok(factor),
            _ => Err(ProcessorError::Internal(
                "minimax_m31 plan: patch_size * merge_size must be a positive u32".into(),
            )),
        }
    }

    fn long_side(&self, options: ImageOptions, factor: u32) -> Result<u32, ProcessorError> {
        let Some(value) = options.max_long_side_pixel else {
            return Ok(self.default_long_side);
        };
        if !(MIN_LONG_SIDE_PIXEL..=MAX_LONG_SIDE_PIXEL).contains(&value)
            || value % i64::from(factor) != 0
        {
            return Err(ProcessorError::InvalidRequest(format!(
                "max_long_side_pixel must be a multiple of {factor} in \
                 [{MIN_LONG_SIDE_PIXEL}, {MAX_LONG_SIDE_PIXEL}], got {value}"
            )));
        }
        Ok(value as u32)
    }

    pub fn plan_image(
        &self,
        size: ImageSize,
        options: ImageOptions,
    ) -> Result<ImagePlan, ProcessorError> {
        let factor = self.factor()?;
        let long_side = self.long_side(options, factor)?;
        if options.max_long_side_pixel.is_none() && self.max_pixels.is_some() {
            return Err(ProcessorError::Internal(
                "minimax_m31 plan: a server image max_pixels is not supported".into(),
            ));
        }
        let resized = aligned_size(size, factor, long_side)?;
        let pixels = u64::from(resized.height) * u64::from(resized.width);
        if pixels > MAX_IMAGE_PIXELS {
            return Err(ProcessorError::InvalidRequest(format!(
                "image pixels exceed {MAX_IMAGE_PIXELS}, got {pixels} ({}x{})",
                resized.width, resized.height
            )));
        }
        let thw = [
            1,
            resized.height / self.patch_size,
            resized.width / self.patch_size,
        ];
        Ok(ImagePlan {
            size,
            num_tokens: thw[1] * thw[2] / (self.merge_size * self.merge_size),
            grid: Some(ImageGrid { resized, thw }),
        })
    }

    pub fn plan_request(
        &self,
        input_ids: &[i32],
        images: &[ImageInput<'_>],
    ) -> Result<PlannedRequest, ProcessorError> {
        let placeholders = input_ids
            .iter()
            .filter(|&&id| id == self.image_token_id)
            .count();
        if placeholders > images.len() {
            return Err(ProcessorError::InvalidRequest(format!(
                "Prompt has {placeholders} image placeholders but {} image inputs were provided",
                images.len()
            )));
        }
        let factor = self.factor()?;
        if placeholders > 0 {
            for image in images {
                self.long_side(image.options, factor)?;
            }
            if placeholders < images.len()
                && images
                    .iter()
                    .any(|image| image.options.max_long_side_pixel.is_some())
            {
                return Err(ProcessorError::InvalidRequest(format!(
                    "max_long_side_pixel needs one loaded image per image item, got \
                     {placeholders} images for {} items",
                    images.len()
                )));
            }
        }
        let images = &images[..placeholders];
        let sizes = images
            .iter()
            .map(|image| probe_image_size(image.bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let plans = sizes
            .iter()
            .zip(images)
            .map(|(&size, image)| self.plan_image(size, image.options))
            .collect::<Result<Vec<_>, _>>()?;
        let tokens = WrappedImageTokens {
            start: self.image_start_token_id,
            image: self.image_token_id,
            end: self.image_end_token_id,
        };
        let expanded = tokens.expand(input_ids, &plans)?;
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
