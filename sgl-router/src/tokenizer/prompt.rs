// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::{adapter, TokenizerRegistry};
use crate::discovery::ModelId;
use sglang_processor::mm_plan::{
    ExpandedImageChat, ImageChat, ImageChatDecline, ImagePlanner, RenderedImageChat,
};
use sglang_processor::ProcessorError;
use std::sync::atomic::{AtomicU64, Ordering};

/// Tokens produced at ingress for routing and optional engine forwarding.
pub struct RequestTokens {
    /// The prompt token ids.
    pub ids: Vec<u32>,
    /// Whether the IDs came from rendered chat messages.
    /// Forwarding also requires the request safety guard.
    pub rendered_from_chat: bool,
}

/// Whether the caller pre-tokenized the prompt (`input_ids` present and not
/// null). Such a request is never re-rendered: its ids drive routing and the
/// body is forwarded untouched, malformed values included, for the engine to
/// validate.
pub fn has_caller_input_ids(value: &serde_json::Value) -> bool {
    value.get("input_ids").is_some_and(|v| !v.is_null())
}

/// Tokenizes a request for routing. Caller `input_ids` win; chat-rendered
/// tokens may also be forwarded to the engine (the chat route decides); raw
/// prompt tokens are routing-only.
pub fn request_tokens_for(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    value: &serde_json::Value,
) -> Option<RequestTokens> {
    if has_caller_input_ids(value) {
        // A flat u32 array (empty included) supplies routing tokens; anything
        // else yields none, leaving validation to the engine.
        let ids = serde::Deserialize::deserialize(&value["input_ids"]).ok()?;
        return Some(RequestTokens {
            ids,
            rendered_from_chat: false,
        });
    }
    if tokenizers.has_chat_formatter(&model_id.0)
        && value.get("messages").is_some_and(|m| m.is_array())
    {
        if let Some(ids) = tokenizers.encode_chat_for_routing(&model_id.0, value) {
            return Some(RequestTokens {
                ids,
                rendered_from_chat: true,
            });
        }
    }
    let text = extract_prompt_text_from_value(value)?;
    let ids = tokenize_text(tokenizers, model_id, &text)?;
    Some(RequestTokens {
        ids,
        rendered_from_chat: false,
    })
}

pub struct ImagePrompt {
    pub prompt_ids: Vec<u32>,
    pub expanded_ids: Vec<u32>,
    pub image_sizes: Vec<[u32; 2]>,
}

fn unsigned(ids: &[i32]) -> Option<Vec<u32>> {
    ids.iter().map(|&id| u32::try_from(id).ok()).collect()
}

const PLAN_FAILURE_LOG_SAMPLE: u64 = 64;
static PLAN_FAILURES: AtomicU64 = AtomicU64::new(0);

fn log_expansion(value: &serde_json::Value, chat: &ExpandedImageChat) {
    tracing::debug!(
        rid = value["rid"].as_str().unwrap_or("-"),
        images = chat.images.len(),
        placeholder_ids = chat.prompt_ids.len(),
        expanded_ids = chat.input_ids.len(),
        image_tokens = chat
            .images
            .iter()
            .map(|image| image.plan.num_tokens)
            .sum::<u32>(),
        "mm_expand"
    );
}

fn log_plan_failure(value: &serde_json::Value, error: &ProcessorError) {
    let earlier = PLAN_FAILURES.fetch_add(1, Ordering::Relaxed);
    let rid = value["rid"].as_str().unwrap_or("-");
    if earlier.is_multiple_of(PLAN_FAILURE_LOG_SAMPLE) {
        tracing::info!(rid, %error, failures = earlier + 1, "mm_expand failed");
    } else {
        tracing::debug!(rid, %error, failures = earlier + 1, "mm_expand failed");
    }
}

fn rendered_tokens(
    tokenizers: &TokenizerRegistry,
    rendered: RenderedImageChat,
) -> Option<RequestTokens> {
    if rendered.prompt_ids.is_empty() {
        return None;
    }
    Some(RequestTokens {
        ids: super::tag_images(
            rendered.prompt_ids,
            tokenizers.media_token_ids(),
            &rendered.images,
        ),
        rendered_from_chat: true,
    })
}

pub fn chat_tokens_for(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    value: &serde_json::Value,
    planner: Option<&ImagePlanner>,
) -> (Option<RequestTokens>, Option<ImagePrompt>) {
    if let Some(planner) = planner.filter(|_| !has_caller_input_ids(value)) {
        match tokenizers.encode_image_chat(&model_id.0, value, planner) {
            Some(ImageChat::Expanded(chat)) => {
                log_expansion(value, &chat);
                if let (Some(prompt_ids), Some(expanded_ids)) =
                    (unsigned(&chat.prompt_ids), unsigned(&chat.input_ids))
                {
                    let tokens = RequestTokens {
                        ids: super::tag_planned_images(
                            prompt_ids.clone(),
                            tokenizers.media_token_ids(),
                            &chat.images,
                        ),
                        rendered_from_chat: true,
                    };
                    let prompt = ImagePrompt {
                        prompt_ids,
                        expanded_ids,
                        image_sizes: chat
                            .images
                            .iter()
                            .map(|image| [image.plan.size.width, image.plan.size.height])
                            .collect(),
                    };
                    return (Some(tokens), Some(prompt));
                }
            }
            Some(ImageChat::Declined(decline, rendered)) => {
                if let ImageChatDecline::Plan(error) = &decline {
                    log_plan_failure(value, error);
                }
                if let Some(tokens) =
                    rendered.and_then(|rendered| rendered_tokens(tokenizers, rendered))
                {
                    return (Some(tokens), None);
                }
            }
            None => {}
        }
    }
    (request_tokens_for(tokenizers, model_id, value), None)
}

/// Tokenizes text with the model tokenizer.
fn tokenize_text(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    text: &str,
) -> Option<Vec<u32>> {
    let tokenizer = tokenizers.get(&model_id.0)?;
    match crate::off_worker::run(|| adapter::encode(&tokenizer, text)) {
        Ok(ids) if !ids.is_empty() => Some(ids),
        Ok(_) => None,
        Err(e) => {
            tracing::warn!(
                model = %model_id,
                error = %e,
                "ingress tokenize failed; routing/forwarding skips this prompt",
            );
            None
        }
    }
}

/// Extracts raw prompt text from a parsed request body.
///
/// Supported shapes (in priority order):
///   1. `"prompt": "..."` — `/v1/completions`-style.
///   2. `"prompt": ["...", "..."]` — `/v1/completions` array form;
///      concatenated with `"\n"`.
///   3. `"messages": [{"content": "..."}]` — `/v1/chat/completions`
///      with string content; concatenated with `"\n"`.
///   4. `"messages": [{"content": [{"text": "..."}]}]` — chat with
///      multimodal content blocks; text-only blocks concatenated.
///   5. `"text": "..."` — SGLang `/generate` native form.
///
pub(crate) fn extract_prompt_text_from_value(v: &serde_json::Value) -> Option<String> {
    if let Some(s) = v.get("prompt").and_then(|p| p.as_str()) {
        return Some(s.to_string());
    }
    if let Some(arr) = v.get("prompt").and_then(|p| p.as_array()) {
        let parts: Vec<&str> = arr.iter().filter_map(|x| x.as_str()).collect();
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    if let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) {
        let mut buf = String::new();
        for m in msgs {
            match m.get("content") {
                Some(serde_json::Value::String(s)) => {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(s);
                }
                Some(serde_json::Value::Array(parts)) => {
                    for part in parts {
                        if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                            if !buf.is_empty() {
                                buf.push('\n');
                            }
                            buf.push_str(t);
                        }
                    }
                }
                _ => {}
            }
        }
        if !buf.is_empty() {
            return Some(buf);
        }
    }
    if let Some(s) = v.get("text").and_then(|t| t.as_str()) {
        return Some(s.to_string());
    }
    None
}
