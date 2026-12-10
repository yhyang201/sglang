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

#[cfg(test)]
mod tests {
    use dynamo_tokenizers::EncodeSegment;
    use serde_json::json;

    use super::super::tests::{jpeg, minimax_planner, png};
    use super::super::{ImageSize, ImageSizePolicy, content_digest};
    use super::*;

    struct WordTokenizer;

    impl TextTokenizer for WordTokenizer {
        fn encode(
            &self,
            text: &str,
            _add_special_tokens: bool,
        ) -> Result<Vec<i32>, ProcessorError> {
            Ok(text
                .split_inclusive("]<]image[>[")
                .flat_map(|piece| match piece.strip_suffix("]<]image[>[") {
                    Some(text) => vec![text.len() as i32 + 1, 200025],
                    None => vec![piece.len() as i32 + 1],
                })
                .collect())
        }

        fn encode_chat(
            &self,
            prompt: &[EncodeSegment<'_>],
            continuation: &str,
        ) -> Result<Vec<i32>, ProcessorError> {
            assert!(continuation.is_empty());
            let text: String = prompt.iter().map(|segment| segment.text).collect();
            self.encode(&text, false)
        }
    }

    fn minimax() -> ChatFormatter {
        let template = "{% for m in messages %}{% if m.content is string %}{{ m.content }}\
            {% else %}{% for p in m.content %}{% if p.type == 'image' %}]<]image[>[\
            {% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}|{% endfor %}";
        ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": template}),
            Some("minimax_m3_vl"),
        )
        .unwrap()
    }

    fn planner(image_size: ImageSizePolicy) -> ImagePlanner {
        minimax_planner(image_size)
    }

    fn data_url(mime: &str, bytes: &[u8]) -> String {
        format!(
            "data:{mime};base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        )
    }

    fn image(url: String) -> Value {
        json!({"type": "image_url", "image_url": {"url": url}})
    }

    fn chat(parts: Vec<Value>) -> Value {
        json!({"messages": [{"role": "user", "content": parts}]})
    }

    fn expand(request: &Value, image_size: ImageSizePolicy) -> ImageChat {
        minimax().encode_image_chat_request(
            request,
            &HashMap::new(),
            &WordTokenizer,
            &planner(image_size),
        )
    }

    #[test]
    fn expands_an_inline_image_chat() {
        let first = png(448, 448);
        let second = jpeg(448, 224, 6);
        let request = chat(vec![
            json!({"type": "text", "text": "ab"}),
            image(data_url("image/png", &first)),
            json!({"type": "text", "text": "c"}),
            image(data_url("image/jpeg", &second)),
        ]);
        let ImageChat::Expanded(chat) = expand(&request, ImageSizePolicy::ExifOriented) else {
            panic!("not expanded");
        };
        assert_eq!(chat.prompt_ids, [3, 200025, 2, 200025, 2]);
        let mut want = vec![3, 200024];
        want.extend([200025; 256]);
        want.extend([200026, 2, 200024]);
        want.extend([200025; 128]);
        want.extend([200026, 2]);
        assert_eq!(chat.input_ids, want);
        let offsets: Vec<_> = chat.images.iter().map(|image| image.offset).collect();
        assert_eq!(offsets, [(2, 257), (261, 388)]);
        let counts: Vec<_> = chat
            .images
            .iter()
            .map(|image| image.plan.num_tokens)
            .collect();
        assert_eq!(counts, [256, 128]);
        assert_eq!(
            chat.images[1].plan.size,
            ImageSize {
                height: 448,
                width: 224
            }
        );
        assert_eq!(chat.images[0].digest, content_digest(&first));
        assert_eq!(chat.images[1].digest, content_digest(&second));

        let ImageChat::Expanded(stored) = expand(&request, ImageSizePolicy::Stored) else {
            panic!("not expanded");
        };
        assert_eq!(
            stored.images[1].plan.size,
            ImageSize {
                height: 224,
                width: 448
            }
        );
    }

    #[test]
    fn declines_what_it_cannot_reproduce() {
        let inline = || image(data_url("image/png", &png(448, 448)));
        let mut detail = inline();
        detail["image_url"]["detail"] = json!("low");
        let mut extra_key = inline();
        extra_key["uuid"] = json!("a");
        for (request, want) in [
            (
                chat(vec![json!({"type": "text", "text": "hi"})]),
                ImageChatDecline::NoImages,
            ),
            (json!({"messages": "hi"}), ImageChatDecline::NoImages),
            (
                chat(vec![image("https://example.com/a.png".into())]),
                ImageChatDecline::UnsupportedContent,
            ),
            (chat(vec![detail]), ImageChatDecline::UnsupportedContent),
            (chat(vec![extra_key]), ImageChatDecline::UnsupportedContent),
            (
                chat(vec![
                    inline(),
                    json!({"type": "file", "file": {"file_data": "data:image/png;base64,AA=="}}),
                ]),
                ImageChatDecline::UnsupportedContent,
            ),
            (
                chat(vec![
                    inline(),
                    json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}),
                ]),
                ImageChatDecline::UnsupportedContent,
            ),
            (
                chat(vec![image("data:image/png,raw".into())]),
                ImageChatDecline::UndecodableImage,
            ),
        ] {
            let ImageChat::Declined(decline, _) = expand(&request, ImageSizePolicy::ExifOriented)
            else {
                panic!("{request}: expanded");
            };
            assert_eq!(decline, want, "{request}");
        }
        let refused = chat(vec![image(data_url("image/png", &png(1, 448)))]);
        assert!(matches!(
            expand(&refused, ImageSizePolicy::ExifOriented),
            ImageChat::Declined(ImageChatDecline::Plan(_), _)
        ));
        let text_only = ChatFormatter::deepseek_v4(true, None).unwrap();
        assert_eq!(
            text_only.encode_image_chat_request(
                &chat(vec![inline()]),
                &HashMap::new(),
                &WordTokenizer,
                &planner(ImageSizePolicy::ExifOriented),
            ),
            ImageChat::Declined(ImageChatDecline::NotRendered, None)
        );
    }

    #[test]
    fn a_decline_after_rendering_returns_the_render() {
        let refused = data_url("image/png", &png(1, 448));
        let request = chat(vec![
            json!({"type": "text", "text": "ab"}),
            image(refused.clone()),
            image("data:image/png,raw".into()),
        ]);
        let ImageChat::Declined(ImageChatDecline::UndecodableImage, Some(rendered)) =
            expand(&request, ImageSizePolicy::ExifOriented)
        else {
            panic!("not declined after rendering");
        };
        assert_eq!(
            rendered,
            RenderedImageChat {
                prompt_ids: vec![3, 200025, 1, 200025, 2],
                images: vec![refused.clone(), "data:image/png,raw".into()],
            }
        );
        let request = chat(vec![
            json!({"type": "text", "text": "ab"}),
            image(refused.clone()),
        ]);
        let ImageChat::Declined(ImageChatDecline::Plan(_), Some(rendered)) =
            expand(&request, ImageSizePolicy::ExifOriented)
        else {
            panic!("not declined after rendering");
        };
        assert_eq!(rendered.prompt_ids, [3, 200025, 2]);
        assert_eq!(rendered.images, [refused]);
        let remote = chat(vec![image("https://example.com/a.png".into())]);
        assert_eq!(
            expand(&remote, ImageSizePolicy::ExifOriented),
            ImageChat::Declined(ImageChatDecline::UnsupportedContent, None)
        );
    }

    #[test]
    fn inline_image_parts_carry_only_a_data_url() {
        let url = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
        assert!(is_inline_image_part(&url("data:image/png;base64,AA==")));
        assert!(!is_inline_image_part(&url("https://example.com/a.png")));
        let mut detail = url("data:image/png;base64,AA==");
        detail["image_url"]["detail"] = json!("auto");
        assert!(!is_inline_image_part(&detail));
        assert!(!is_inline_image_part(
            &json!({"type": "image_url", "image_url": "data:image/png;base64,AA=="})
        ));
        assert!(!is_inline_image_part(&json!({"type": "text", "text": "x"})));
    }

    #[test]
    fn data_urls_decode_only_as_base64() {
        assert_eq!(
            decode_data_url("data:image/png;base64,aGVsbG8="),
            Some(b"hello".to_vec())
        );
        assert_eq!(decode_data_url("data:image/png,hello"), None);
        assert_eq!(decode_data_url("data:image/png;base64,!!"), None);
        assert_eq!(decode_data_url("https://example.com/a.png"), None);
    }
}
