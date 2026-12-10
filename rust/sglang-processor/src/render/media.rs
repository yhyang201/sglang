//! The images a chat request carries, in the order SGLang's Python path collects them.

use serde_json::Value;

use super::models::{deepseek_v4_inlines_image_mime, deepseek_v4_inlines_image_url};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemoteImageInlining {
    deepseek_recipe: bool,
}

impl RemoteImageInlining {
    pub(super) const DEEPSEEK_RECIPE: Self = Self {
        deepseek_recipe: true,
    };

    pub fn allows_url(self, url: &str) -> bool {
        !self.deepseek_recipe || deepseek_v4_inlines_image_url(url)
    }

    pub fn allows_mime(self, mime: &str) -> bool {
        !self.deepseek_recipe || deepseek_v4_inlines_image_mime(mime)
    }
}

#[cfg(feature = "tokenizer")]
pub(super) fn has_media_parts(request: &Value) -> bool {
    request["messages"].as_array().is_some_and(|messages| {
        messages.iter().any(|message| {
            message["content"]
                .as_array()
                .is_some_and(|parts| parts.iter().any(|part| part["type"] != "text"))
        })
    })
}

/// The source (URL, `data:` URL, file path or bare base64) of every image part
/// of `messages`, in message order then part order, any role. Mirrors
/// `parser/jinja_template_utils.py::process_content_for_template_format` (the
/// "openai" content format), which builds `image_data` from the same walk and
/// fails on an image part without a URL.
pub fn extract_images(messages: &Value) -> Result<Vec<String>, String> {
    let parts = (messages.as_array().into_iter().flatten())
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
        .filter(|part| matches!(part["type"].as_str(), Some("image_url" | "input_image")));
    parts
        .map(|part| {
            image_url(part)
                .map(str::to_owned)
                .ok_or_else(|| "image content part has no image_url url".to_owned())
        })
        .collect()
}

/// The source of every `video_url` part of `messages`, in message order then
/// part order, as `process_content_for_template_format` builds `video_data`;
/// a part without a URL fails, as there.
pub fn extract_videos(messages: &Value) -> Result<Vec<String>, String> {
    let parts = (messages.as_array().into_iter().flatten())
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
        .filter(|part| part["type"] == "video_url");
    parts
        .map(|part| {
            (part["video_url"]["url"].as_str())
                .map(str::to_owned)
                .ok_or_else(|| "video content part has no video_url url".to_owned())
        })
        .collect()
}

/// `image_url` is an object with `url`, or (the flat form) the URL itself.
fn image_url(part: &Value) -> Option<&str> {
    match &part["image_url"] {
        Value::String(url) => Some(url),
        object => object["url"].as_str(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn collects_images_in_message_then_part_order_for_any_role() {
        let messages = json!([
            {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "a"}}]},
            {"role": "user", "content": "text only"},
            {"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "input_image", "image_url": "b"},
                {"type": "video_url", "video_url": {"url": "c"}},
                {"type": "image_url", "image_url": {"url": "d", "detail": "high"}},
            ]},
            {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "e"}}]},
        ]);
        assert_eq!(extract_images(&messages).unwrap(), ["a", "b", "d", "e"]);
        assert!(
            extract_images(&json!([{"role": "user", "content": "x"}]))
                .unwrap()
                .is_empty()
        );
    }

    /// An image part without a URL (say, only a `uuid`) fails the request, as
    /// in Python, rather than leaving its placeholder without an image.
    #[test]
    fn refuses_image_part_without_url() {
        for part in [
            json!({"type": "image_url", "image_url": null, "uuid": "cached"}),
            json!({"type": "image_url", "image_url": {"detail": "high"}}),
            json!({"type": "input_image"}),
        ] {
            let messages = json!([{"role": "user", "content": [part]}]);
            assert!(extract_images(&messages).is_err(), "{messages}");
        }
    }

    #[test]
    fn deepseek_recipe_inlines_only_what_it_accepts() {
        let recipe = RemoteImageInlining::DEEPSEEK_RECIPE;
        for mime in [
            "image/png",
            "image/jpeg",
            "image/jpg",
            "image/gif",
            "image/webp",
        ] {
            assert!(recipe.allows_mime(mime), "{mime}");
        }
        for mime in [
            "image/bmp",
            "image/tiff",
            "image/svg+xml",
            "application/octet-stream",
        ] {
            assert!(!recipe.allows_mime(mime), "{mime}");
            assert!(RemoteImageInlining::default().allows_mime(mime), "{mime}");
        }
        let url = |len: usize| format!("https://example.com/{}", "a".repeat(len - 20));
        assert_eq!(url(8192).len(), 8192);
        assert!(recipe.allows_url(&url(8192)));
        assert!(!recipe.allows_url(&url(8193)));
        assert!(RemoteImageInlining::default().allows_url(&url(8193)));
    }
}
