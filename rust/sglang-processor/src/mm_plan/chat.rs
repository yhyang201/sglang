use std::collections::HashMap;

use base64::Engine as _;
use serde_json::Value;

use super::{ImageInput, ImageOptions, ImagePlanner, PlannedImage};
use crate::{ChatFormatter, ProcessorError, TextTokenizer};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedImageChat {
    pub prompt_ids: Vec<i32>,
    pub input_ids: Vec<i32>,
    pub images: Vec<PlannedImage>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedImageChat {
    pub prompt_ids: Vec<u32>,
    pub images: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageChatDecline {
    NoImages,
    UnsupportedContent,
    NotRendered,
    Render(ProcessorError),
    UndecodableImage,
    Plan(ProcessorError),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageChat {
    Expanded(ExpandedImageChat),
    Declined(ImageChatDecline, Option<RenderedImageChat>),
}

pub fn is_inline_image_part(part: &Value) -> bool {
    let (Some(fields), Some(image)) = (part.as_object(), part["image_url"].as_object()) else {
        return false;
    };
    part["type"] == "image_url"
        && fields.len() == 2
        && image.len() == 1
        && image
            .get("url")
            .and_then(Value::as_str)
            .is_some_and(|url| url.starts_with("data:"))
}

pub fn decode_data_url(source: &str) -> Option<Vec<u8>> {
    let (header, payload) = source.strip_prefix("data:")?.split_once(',')?;
    if !header.ends_with(";base64") {
        return None;
    }
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .ok()
}

pub fn check_image_chat(request: &Value) -> Result<(), ImageChatDecline> {
    if parts(request).all(|part| part["type"] == "text") {
        return Err(ImageChatDecline::NoImages);
    }
    if !parts(request).all(|part| part["type"] == "text" || is_inline_image_part(part)) {
        return Err(ImageChatDecline::UnsupportedContent);
    }
    Ok(())
}

fn parts(request: &Value) -> impl Iterator<Item = &Value> {
    request["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
}

impl ChatFormatter {
    pub fn encode_image_chat_request(
        &self,
        request: &Value,
        defaults: &HashMap<String, Value>,
        tokenizer: &dyn TextTokenizer,
        planner: &ImagePlanner,
    ) -> ImageChat {
        let rendered = match self.render_image_chat(request, defaults, tokenizer) {
            Ok(rendered) => rendered,
            Err(decline) => return ImageChat::Declined(decline, None),
        };
        match expand_image_chat(&rendered, planner) {
            Ok(chat) => ImageChat::Expanded(chat),
            Err(decline) => ImageChat::Declined(decline, Some(rendered)),
        }
    }

    fn render_image_chat(
        &self,
        request: &Value,
        defaults: &HashMap<String, Value>,
        tokenizer: &dyn TextTokenizer,
    ) -> Result<RenderedImageChat, ImageChatDecline> {
        check_image_chat(request)?;
        let encoded = self
            .encode_chat_request_with_images(request, defaults, tokenizer)
            .ok_or(ImageChatDecline::NotRendered)?
            .map_err(ImageChatDecline::Render)?;
        Ok(RenderedImageChat {
            prompt_ids: encoded.ids,
            images: encoded.images,
        })
    }
}

fn expand_image_chat(
    rendered: &RenderedImageChat,
    planner: &ImagePlanner,
) -> Result<ExpandedImageChat, ImageChatDecline> {
    if rendered.prompt_ids.is_empty() || rendered.images.is_empty() {
        return Err(ImageChatDecline::NotRendered);
    }
    let decoded = rendered
        .images
        .iter()
        .map(|source| decode_data_url(source))
        .collect::<Option<Vec<_>>>()
        .ok_or(ImageChatDecline::UndecodableImage)?;
    let prompt_ids = rendered
        .prompt_ids
        .iter()
        .map(|&id| i32::try_from(id))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            ImageChatDecline::Plan(ProcessorError::InvalidRequest(
                "a prompt id exceeds i32".into(),
            ))
        })?;
    let inputs: Vec<ImageInput<'_>> = decoded
        .iter()
        .map(|bytes| ImageInput {
            bytes,
            options: ImageOptions::default(),
        })
        .collect();
    let planned = planner
        .plan_request(&prompt_ids, &inputs)
        .map_err(ImageChatDecline::Plan)?;
    Ok(ExpandedImageChat {
        prompt_ids,
        input_ids: planned.input_ids,
        images: planned.images,
    })
}
