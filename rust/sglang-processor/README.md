# SGLang processor

A thin wrapper over Dynamo's frontend crates (`dynamo-renderer`,
`dynamo-tokenizers`, `dynamo-parsers`, `dynamo-multimodal`), shared by SGLang's
Rust hosts.

**Rule.** Each feature calls Dynamo directly. SGLang code exists only where
Dynamo differs from SGLang's Python serving behavior, or lacks a model; that
code names the Python source it mirrors. Hosts own request types, sampling,
validation, transport and runtime.

Hosts use the re-exported `dynamo_protocols`, `dynamo_renderer`,
`dynamo_tokenizers` and `dynamo_multimodal` so their Dynamo versions match the
processor's.

The `render`, `tokenizer`, `parser` and `mm` features (all default) gate each
component and its Dynamo crate, so a host that only renders and tokenizes
skips `dynamo-parsers`.

```text
src/
  model_files.rs   find files in a model dir or the HF cache
  tokenizer/       encode prompts
  render/          chat request -> prompt
    models/        model-specific SGLang code
    legacy/        conversation.py templates
  mm/              image bytes + prompt ids -> model inputs
  mm_plan/         image headers + prompt ids -> expanded ids, without decoding
  parser/          engine output -> chat events
  deepseek_output.rs  DeepSeek-V4 / V4.1 output ids -> reasoning, content, tool calls
  openai/          OpenAI requests over /generate
```

## model_files

```rust
resolve_model_file(path, revision, filename) -> Option<String>
resolve_tokenizer_file(path, revision) -> Option<String>
```

SGLang-only, because Dynamo has no file discovery. `path` is a file, a model
directory, or an HF repo id that is read from the local HF cache without
network access. Tokenizer discovery prefers `tiktoken.model` / `*.tiktoken`
when `tokenizer_config.json` names a tiktoken class, then falls back to
`tokenizer.json`.

## tokenizer

```rust
load_tokenizer(path, revision, add_special_tokens) -> Result<dynamo_tokenizers::Tokenizer, String>
DynamoTokenizer::new(without_specials, with_specials)
trait TextTokenizer { encode(text, add_special_tokens), encode_segments(segments, add_special_tokens) }
```

Pass-through. `load_tokenizer` calls `Tokenizer::from_file_with_options`, and
`encode` / `encode_segments` call the Dynamo tokenizer. Dynamo fixes
`add_special_tokens` at load time, so `DynamoTokenizer` holds one handle per
setting and picks one per request.

## render

```rust
select_chat_formatter(&ChatFormatterOptions) -> (Option<ChatFormatter>, Option<String>)
load_chat_formatter(tokenizer_config, model_path, model_type, chat_template) -> Result<ChatFormatter, TemplateError>
ChatFormatter::render_prompt(&dyn OAIChatLikeRequest) -> Result<RenderedPrompt, TemplateError>
ChatFormatter::render_request(serde_json::Value, &default_kwargs) -> Result<(RenderedPrompt, String), TemplateError>  // DeepSeek-V4, V4.1, GLM-5.3, Kimi K3, MiniMax-M3, Qwen3.8, StepFun
ChatFormatter::render_request_with_images(serde_json::Value, &default_kwargs) -> Result<(RenderedPrompt, String, Vec<String>), TemplateError>  // GLM-5.3-Flash, MiniMax-M3, Qwen3.8
ChatFormatter::deepseek_v4(v41, tokenizer_json) -> Result<ChatFormatter, String>
ChatFormatter::encode_request(serde_json::Value, &default_kwargs) -> Option<Result<Vec<u32>, TemplateError>>  // DeepSeek-V4, V4.1
ChatFormatter::encode_chat_request_with_images(&body, &default_kwargs, &dyn TextTokenizer) -> Option<Result<EncodedPrompt, ProcessorError>>  // + tokenizer
ChatFormatter::remote_image_inlining() -> RemoteImageInlining
ChatFormatter::resolve_thinking(&mut kwargs, tools_enabled, named_tool_choice) -> Option<bool>
ChatFormatter::stop_strs() -> Option<OneOrMany<String>>
requested_effort(&body) -> Option<&Value>
requested_thinking(&body) -> Option<bool>
extract_images(&messages) -> Vec<String>
```

`select_chat_formatter` (`selection.rs`) picks a formatter from
`config.json`. A `ChatFormatterOptions::chat_template` override skips the
native formatters.

| Model | Formatter |
|---|---|
| DeepSeek V4, V4.1 | `models/deepseek_v4.rs` on deepseek-recipe |
| GLM-5.3, GLM-5.3-Flash | `models/glm53.rs` on the checkpoint's Jinja template, picked by the template |
| Kimi K3 | `models/kimi_k3.rs` on Dynamo's K3 formatter |
| MiniMax-M3, MiniMax-M3.1-Flash | `models/minimax_m3.rs` on the checkpoint's Jinja template, picked by `model_type` (`minimax_m3_vl`), or by the template without a `config.json` |
| Qwen3.8 (Max, 27B, Flash-Next) | `models/qwen38.rs` on the checkpoint's Jinja template, picked by the template |
| Step-3.5-Flash, Step-3.7-Flash, Step-5-Preview | `models/step3p5.rs` on the checkpoint's Jinja template, picked by the template |
| DeepSeek V3.2, Inkling, other Dynamo native models | Dynamo native formatter, with SGLang's thinking defaults |
| Everything else | `load_chat_formatter` |

`load_chat_formatter` (`loader.rs`) follows Python's `template_manager.py`
order: a built-in name first; with no `--chat-template`, a legacy template
inferred from the model path, then the tokenizer config's Jinja template; with a
`--chat-template` file (`.jinja` or JSON), that file. On a missing template, the
error string is returned so the host can report it per request.

`render_prompt` is pass-through to `OAIPromptFormatter::render_prompt` for
native formatters. It keeps Dynamo's segments so Kimi K3 can encode with
`encode_segments`. Jinja templates render to one string, since SGLang tokenizes
the rendered prompt whole: a control-token spelling in request text encodes as
that control token, Harmony templates included.
`render_request` takes the SGLang request body, because DeepSeek-V4 and V4.1 read
`task`, `continue_final_message` and the `reasoning` object, which
`OAIChatLikeRequest` lacks, and GLM-5.3, MiniMax-M3, Qwen3.8 and StepFun build their
template context from it as SGLang does. It returns the continuation prefix separately, since
SGLang tokenizes it on its own. `default_kwargs` are the server's
`--default-chat-template-kwargs`, which apply after the request's own values.
On a DeepSeek formatter, `render_prompt` rebuilds the body from the trait; on
Kimi K3 it keeps Dynamo's request semantics, which typed hosts rely on.
DeepSeek prompts are segmented at their special tokens, and `encode_request`
encodes them with the checkpoint's `tokenizer.json`, plain text without the
added vocabulary, as SGLang's recipe path does; `deepseek_v4` lets a host that
fetches model files itself, such as sgl-router, build the formatter with that
file. `requested_effort` and
`requested_thinking` (`reasoning.rs`) port `protocol.py`'s `reasoning` handling
once, for the renderer and DeepSeek-V4 and V4.1 alike. The SGLang additions hook in as follows:

| Code | Mirrors | Hook |
|---|---|---|
| `thinking.rs` | `parser/template_detection.py` | Reads the Jinja template's thinking toggle and its default; `resolve_thinking` writes that default into the kwargs before rendering. |
| `legacy/` | `parser/conversation.py` | Replaces Dynamo: a native port of `Conversation.get_prompt()`, the built-in templates, and model-path inference. |
| `models/deepseek_v4.rs` | `entrypoints/openai/serving_deepseek_recipe.py`, `parser/deepseek_recipe_renderer.py` | Replaces the OAI formatter. It applies SGLang's request semantics (thinking, request and default effort, the env effort, V4.1 numeric budgets, the final assistant turn, `task`, the handler's tool dumps) around deepseek-recipe's Chat Completions conversion and V4 / V4.1 encodings. Media is left to the engine. |
| `models/pydantic_dump.rs` | `protocol.py` | The message, tool-call and tool dumps that GLM-5.3, Kimi K3, MiniMax-M3, Qwen3.8 and StepFun render from. |
| `models/template_context.rs` | `serving_chat.py` (`_apply_jinja_template`) | Hands MiniMax-M3's and StepFun's templates the messages SGLang prepared, under a private context key the template is wrapped to read, so Dynamo's content rewrites never reach them. |
| `models/glm53.rs` | `serving_chat.py` (`_process_messages`, `_apply_jinja_template`), `template_detection.py` | Picked by the template (`_is_glm53`). Builds the template context SGLang builds (message and tool dumps, parsed tool arguments, kwargs over the effort, server defaults), then renders it with Dynamo's Jinja formatter, text parts concatenated as the template does. `render_request_with_images` also renders `image_url` parts with a URL object as `{"type": "image"}`, which GLM-5.3-Flash's template prints as `<|begin_of_image|><|image|><|end_of_image|>`, and returns their sources in message then part order, as Python collects `image_data`; it declines images in tool results or before a continued final message, and a prompt whose image tokens differ from the image count or that holds a video or audio token. Other media, a `chat_template` kwarg, `-0` and U+001C..U+001F in assistant content are left to the engine. |
| `models/kimi_k25.rs` | the Kimi K2.5 checkpoint's tool encoder | Adds `tools_ts_str` (TypeScript tool declarations) to the kwargs before the Jinja render. |
| `models/kimi_k3.rs` | `serving_chat.py` (`_prepare_kimi_k3_messages`, `_encode_messages`), the checkpoint's `encoding_k3.py` | Replaces the OAI formatter's request handling. It prepares the messages, tools, thinking effort, `tool_choice` and `response_format` as SGLang does, then calls Dynamo's `KimiK3Formatter`. Shapes Dynamo renders differently are left to the engine. |
| `models/minimax_m3.rs` | `serving_chat.py` (`_validate_minimax_m3_request`, `_normalize_minimax_m3_request`, `_canonicalize_tool_message_order`, `_apply_jinja_template`), `template_detection.py` | Picked by `model_type == "minimax_m3_vl"` (`is_minimax_m3`), or by the template (`_is_minimax_m3`) without a `config.json`, for M3 and M3.1. Rejects what SGLang's M3 contract rejects (the `thinking` type, a `reasoning_effort` outside low/medium/high/xhigh/max, a `root` message not first, unanswered or unmatched tool calls), maps `thinking` onto `thinking_mode` and settles the effort before and after the server defaults, sorts tool results into tool-call order, and renders with Dynamo's Jinja formatter, tool-argument floats printed as Python prints them. `render_request_with_images` also renders `image_url` parts, each as the template's `]<]image[>[`, and returns their sources in placeholder order after the tool-result sort, as Python collects `image_data`; it declines image parts under a string content format, beside a `tool_reference` part or before a continued final message, and a prompt whose placeholder count differs from the image count. Other media, `tool_reference` parts in tool results or alone in a turn, floats in tool schemas, `-0` in tool arguments, tool arguments nested beyond serde_json's recursion limit, and a `chat_template` kwarg are left to the engine. |
| `models/qwen38.rs` | `serving_chat.py` (`_process_messages`, `_apply_jinja_template`), `jinja_template_utils.py` | Picked by the template. Builds the template context SGLang builds (message, tool and tool-call dumps, content as the template's content format takes it, kwargs over the effort, server defaults), then renders it with Dynamo's Jinja formatter. A later system turn fails as the template makes it fail, where Dynamo would demote it. On the vision template (27B, Flash-Next), `render_request_with_images` also renders `image_url` parts with a URL object as `{"type": "image"}`, which the template prints as `<|vision_start|><|image_pad|><|vision_end|>` (numbered `Picture N: ` under `add_vision_id`), and returns their sources in message then part order; an image in the system turn fails as the template makes it fail. It declines images in tool results, before a continued final message, or beside text holding U+001C..U+001F, and a prompt whose image tokens differ from the image count or that holds `<|video_pad|>` or `<|vision_pad|>`. Other media, a `chat_template` kwarg, and text or numbers that Python's `trim` or `json.dumps` treat unlike Dynamo's are left to the engine. |
| `models/step3p5.rs` | `serving_chat.py` (`_validate_request`, `_process_messages`, `_apply_jinja_template`), `protocol.py` (`ReasoningEffortType`), `jinja_template_utils.py` | Picked by the template (its `tool_response` turn, `<im_patch>` and Qwen3-Coder tool-call tags), for Step-3.5-Flash, Step-3.7-Flash and Step-5-Preview. Rejects what SGLang rejects before rendering (empty messages, a `tool_choice` naming no tool, invalid or non-object tool arguments, an effort outside the tiers and [0, 0.99], kwargs `apply_chat_template` takes itself, the request's own `chat_template`), reads a numeric-string effort as the float pydantic makes it, builds the template context SGLang builds (message, tool and tool-call dumps, content as the template's content format takes it, kwargs over the effort, server defaults) and renders it with Dynamo's Jinja formatter, which prints argument scalars and floats as Python does. Media, `-0` in tool arguments or schemas, tool arguments nested beyond serde_json's recursion limit, a server-default `chat_template` kwarg, and `bos_token`, `eos_token` or `unk_token` kwargs (Dynamo's own win over them) are left to the engine. |

`extract_images` (`media.rs`) lists a chat's image sources (`image_url` and
`input_image` parts) in message then part order, any role, as Python's
`process_content_for_template_format` collects `image_data`, so a host can hand
them to `mm` in the order the rendered placeholders appear. MiniMax-M3 sorts tool
results before it collects them, so take its sources from
`render_request_with_images` instead.

`encode_chat_request_with_images` (with the `tokenizer` feature) renders a chat
that has a content part other than text with one placeholder per image and
returns its ids and its image sources in placeholder order (`EncodedPrompt`).
DeepSeek-V4 and V4.1 encode with the checkpoint tokenizer
(`encode_multimodal_request`); GLM-5.3-Flash, MiniMax-M3 and Qwen3.8 render with
`render_request_with_images` and encode the prompt and its continuation with the
host's `TextTokenizer::encode_chat`, an unsegmented prompt as one segment that
allows special tokens. It is `None` for a text chat, a formatter that does not
render images, or a request its renderer declines; the host then renders the
chat another way.

`remote_image_inlining` says which remote image URLs a host may replace with a
data URL before rendering without changing the engine's answer:
`allows_url(url)` before the fetch and `allows_mime(mime)` after it. Every
formatter allows any, except DeepSeek-V4 and V4.1: deepseek-recipe refuses a
remote URL longer than `MAX_IMAGE_URL_LEN` (8192 bytes) but takes a remote image
of any type, and refuses a data URL whose media type is not PNG, JPEG, GIF or
WebP (`ImageMediaType::from_mime`).

`stop_strs` returns the legacy template's stop strings; Jinja and native
formatters have none, as in Python.

MiniMax template overrides retain the checkpoint's request rules, but
`content_format.rs` detects the replacement template's content format as Python
does. String templates receive text parts joined with spaces; OpenAI-format
templates receive the individual parts. The renderer restores these prepared
messages in the template context so Dynamo cannot flatten or wrap them again.
Unknown content formats and non-empty parts lists containing only empty text
retain the host fallback.

**Parity.** Each `tests/fixtures/parity/<model>.json` holds requests that
SGLang's Python serving path rendered and tokenized, written by
`tests/scripts/generate_parity.py`. `tests/parity.rs` checks every fixture. To
add a model, follow the
[`processor-model-parity`](../../.claude/skills/processor-model-parity/SKILL.md)
skill.
MiniMax cases can additionally carry `chat_template` to exercise a server-side
template override with the same checkpoint tokenizer. MiniMax, GLM-5.3-Flash and
Qwen3.8 cases can carry `with_images` to render on a multimodal server through
`render_request_with_images`, checking the image sources too.

## mm

```rust
MmProcessor::from_spec(ProcessorSpec, Option<VideoSampling>) -> Result<MmProcessor, ProcessorError>
MmProcessor::process(input_ids, images: &[&[u8]]) -> Result<MmOutput, ProcessorError>
MmProcessor::process_media(input_ids, images, videos: &[MmVideo], text: &dyn TextEncoder) -> Result<MmOutput, ProcessorError>
MmProcessor::process_decoded(input_ids, items: Vec<MmDecoded>, text: &dyn TextEncoder) -> Result<MmOutput, ProcessorError>
```

`process_media` adds videos (`mm/video.rs`, the frame rules of Python's
`qwen_vl_media_processing.py`) and returns images, then videos, as Python's `mm_items`.

`process_decoded` is the same request path after decode, for media a caller
already holds decoded (`DecodedMedia` plus a source hash). `process_media`
decodes into it, so both share the model's processing, prompt expansion and
positions. Video frames are used as given: SGLang's frame sampling and
pre-resize run only on encoded video.

`from_spec` builds Dynamo's family processor from a spec SGLang resolved from
the model's loaded HF processor (`rust_server/multimodal.py::RustMmProcessor.resolve_spec`,
which applies `--image-processor-backend` and `--mm-process-config`). An error
means Dynamo cannot serve that spec, and the host should refuse to start.

`process` (`mod.rs`) is Dynamo's pipeline in order: the content hash of the
encoded bytes, `decode_rgb`, `process_item`, `layout`, `apply_layout` and
`positions`. It returns the placeholder-expanded ids, one feature tensor and its
named aux tensors per image, the inclusive item offsets, and the positions. It
takes prompt ids, not text, and it fetches nothing: tokenizing, fetching and the
prompt length ceiling stay with the host. Dynamo is built without its `parallel`
and `fetch` features, so `process` spawns no threads
(`tests/mm_single_thread.rs`).

Families: Qwen-VL (Qwen2-VL, Qwen2.5-VL, Qwen3-VL (+MoE), Qwen3.5 (+MoE)).
The only SGLang step is in `mod.rs`, mirroring `utils/common.py::_load_image`:
decode without an EXIF transpose, under PIL's decompression-bomb limit.

To add a family, Dynamo implements its `process_item` and `ProcessorSpec` arm,
SGLang's Python gate resolves its spec, and a parity fixture checks it.

**Parity.** Each `tests/fixtures/mm_parity/<model>.json` holds cases that
SGLang's Python CPU path processed, each with the spec SGLang's gate resolved
for it, written by
`tests/scripts/generate_mm_parity.py`: PIL decode and the image processor's CPU
kernels, under the recorded Pillow version. `tests/mm_parity.rs` checks the
expanded ids, offsets, grids, M-RoPE positions and feature bytes of every case,
over the images in `tests/fixtures/mm_parity/images/`.


### Experimental native audio validation

Native gRPC `Generate.audio_data` and the Rust HTTP generate route accept a
single 16 kHz mono PCM16 WAV up to 30 seconds on the opt-in Qwen3-ASR
profile. Use a unified single-node server with TP, PP, and DP all set to 1.
The native launch requires the supported Whisper extractor and tokenizer
markers, with no `--mm-process-config` or processor override. Provide a prompt
with exactly one audio start/pad/end span. The native profile does not fill in
an empty transcription prompt or accept already-expanded pad spans.
The shared Qwen3-ASR family in [`dynamo-multimodal` 0.2.27](https://docs.rs/crate/dynamo-multimodal/0.2.27)
owns feature extraction, token expansion and positions. SGLang uses its
`audio-decode` feature and the PCM16 WAV entry point. The accepted input
formats stay the same even though the dependency builds other codecs.
The worker hands the scheduler Python's padded `[1, 128, 3000]` f32 features
and `[1, 3000]` attention mask, including for short clips.

From `rust/`, run the processor and worker buffer tests on Linux CPU:

```sh
cargo test --locked -p sglang-processor --test qwen3_asr --test mm_parity
cargo test --locked -p sglang-server --lib native_audio
```

For a serving check, use an installed SGLang GPU environment and run from the
repository root. Download `Qwen/Qwen3-ASR-0.6B` at revision
`5eb144179a02acc5e5ba31e748d22b0cf3e303b0` into a writable local `$MODEL_DIR`.
This checkpoint ships the vocabulary and merges. Export the fast tokenizer
beside them for the Rust tokenizer loader:

```sh
python - "$MODEL_DIR" <<'PY'
from pathlib import Path
import sys
from transformers import AutoTokenizer

model = Path(sys.argv[1])
tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, local_files_only=True)
tokenizer.backend_tokenizer.save(str(model / "tokenizer.json"))
PY
PYTHONPATH="$PWD/python" SGLANG_RUST_SERVER=1 SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO=1 \
  python -m sglang.launch_server --host 127.0.0.1 --port 30000 \
  --grpc-port 50051 --model-path "$MODEL_DIR"
```

In another shell, set `WAV` to a short speech sample that meets the input
restrictions and send the same prompt and bytes used for the Python baseline:

```sh
python - "$WAV" <<'PY' | grpcurl -plaintext -import-path proto \
  -proto sglang/api/v1/service.proto -d @ 127.0.0.1:50051 \
  sglang.api.v1.SglangService/Generate
import base64, json, pathlib, sys

audio = base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()).decode()
prompt = "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
print(json.dumps({
    "text": {"one": prompt},
    "audioData": {"item": {"source": "data:audio/wav;base64," + audio}},
    "samplingParams": {"one": {"temperature": 0, "maxNewTokens": "64"}},
    "returnPromptTokenIds": True,
    "stream": False,
}))
PY
```

Record the terminal frame text, prompt IDs and generated IDs. Compare
with Python `/generate` on the same checkpoint and GPU, using flat JSON
(`text`, `audio_data`, and `sampling_params`). Also send one malformed WAV
and one prompt missing the audio placeholder. Both must fail without output.
Qualifying the numerical backend requires comparing features against the
checkpoint's Python `WhisperFeatureExtractor`, in addition to the serving check.
The [audio fixture](tests/fixtures/audio_parity/qwen3-asr-0.6b.audio.json)
records the Qwen3-ASR log-mel rounding difference and eight-clip calibration.
The test checks every float against both limits (max absolute error `1e-4`,
RMS `2e-6`). Token IDs, feature shape, mask, positions and offsets stay exact.

## mm_plan

```rust
ImagePlanner::from_model_files(&ModelConfigs, token_id: &dyn Fn(&str) -> Option<u32>) -> Result<Option<ImagePlanner>, ProcessorError>
ModelConfigs::read(|file_name| -> Option<serde_json::Value>) -> ModelConfigs
ImageFamily::detect(&config_json) -> Option<ImageFamily>
ImageFamily::name() -> &str / ImageFamily::image_size() -> ImageSizePolicy
ImagePlanner::new(ImagePlanSpec, ImageSizePolicy) -> Result<ImagePlanner, ProcessorError>
ImagePlanner::plan_request(input_ids, images: &[ImageInput]) -> Result<PlannedRequest, ProcessorError>
ImagePlanner::image_token_id() -> i32
ImageSizePolicy::probe(bytes) -> Result<ImageSize, ProcessorError>
probe_image_size(bytes) / probe_stored_image_size(bytes) -> Result<ImageSize, ProcessorError>
MinimaxM31ImageSpec::plan_image(ImageSize, ImageOptions) -> Result<ImagePlan, ProcessorError>
MinimaxM31ImageSpec::plan_request(input_ids, images: &[ImageInput], ImageSizePolicy) -> Result<PlannedRequest, ProcessorError>
DynamoImageSpec::new(dynamo_multimodal::registry::ProcessorSpec) -> Result<DynamoImageSpec, ProcessorError>  // mm-plan + mm
DynamoImageSpec::spec() -> &serde_json::Value
DynamoImageSpec::plan_image(ImageSize) -> Result<ImagePlan, ProcessorError>
DynamoImageSpec::plan_request(input_ids, images: &[ImageInput], ImageSizePolicy) -> Result<PlannedRequest, ProcessorError>
content_digest(bytes) -> String

// mm-plan + render + tokenizer
ChatFormatter::encode_image_chat_request(&body, &default_kwargs, &dyn TextTokenizer, &ImagePlanner) -> ImageChat
check_image_chat(&body) -> Result<(), ImageChatDecline>
is_inline_image_part(&part) -> bool
decode_data_url(source) -> Option<Vec<u8>>
```

SGLang-only, behind the `mm-plan` feature (off by default). It expands image
placeholders from the image headers alone: no pixels are decoded. It is for a
host that needs the expanded ids before preprocessing, such as a router. On its
own the feature does not link `dynamo-multimodal` or an image decoder, and plans
only MiniMax-M3.1. With the `mm` feature also on, it plans Qwen-VL, GLM-5.3 and
DeepSeek-V4.1 through `dynamo-multimodal`'s metadata-only token counts; that
build links `dynamo-multimodal`, so `turbojpeg-sys` (built with cmake) and
`image` are in the tree, although the planner never decodes pixels.

### Planner from the model files

`ImagePlanner::from_model_files` builds the planner from the checkpoint's own
files, the ones the host already reads for its tokenizer and chat template.
`ModelConfigs::read` takes a reader that returns a file of the model as JSON, or
`None` when the model ships no such file, and reads `config.json`,
`preprocessor_config.json` and `processor_config.json`. `token_id` looks a token
up in the host's tokenizer (only MiniMax uses it). The result is `Ok(None)` when
the model has no family the planner expands, and `Err` when it has one but its
files do not resolve to a spec (an unknown processor knob, a missing token);
either way the host leaves the images to the engine.

`ImageFamily::detect` picks the family the way SGLang picks its token-space
strategy (`token_space_mm_process/registry.py::strategy_for`): the first entry of
`config.json` `architectures` that a strategy lists in its `models` tuple, after
SGLang's config renames (`configs/qwen4_exp.py`: `model_type` `qwen4_moe` or
`qwen4` makes `Qwen4MoeForConditionalGeneration` and
`Qwen4ForConditionalGeneration` into `Qwen4ExpForConditionalGeneration`;
`configs/deepseek_v41.py`: `model_type` `deepseek_v41` makes
`["DeepseekV41ForCausalLM"]` into `["DeepseekV4ForCausalLM"]`). The size policy
is the strategy's `apply_exif_orientation`:

| family | architectures (`token_space_mm_process/models/`) | image size |
|---|---|---|
| `qwen_vl` | `qwen_vl.py`: Qwen2-VL, Qwen2.5-VL, Qwen3-VL (+MoE), Qwen3.5 (+MoE, MTP), Qwen3-Omni, Qwen4-Exp | `ExifOriented` |
| `glm5_next` | `glm5_next.py`: `Glm5NextForConditionalGeneration` | `ExifOriented` |
| `minimax_m31` | `minimax_m3.py`: `MiniMaxM3SparseForConditionalGeneration` | `ExifOriented` |
| `deepseek_v41` | `deepseek_v41.py`: `DeepseekV4ForCausalLM` | `ExifOriented` |
| `kimi_k3` | `kimi_k3.py`: `KimiK3ForConditionalGeneration`, `KimiK31ForConditionalGeneration` | `Stored` |

Where each spec comes from:

- `qwen_vl`, `glm5_next`, `deepseek_v41`: Dynamo's
  `registry::spec_from_hf_configs(config.json, processor file)`, where the
  processor file is `preprocessor_config.json`, else `processor_config.json`,
  else `{}` (the file order of Dynamo's `spec_from_model_dir`). The host's files
  need not be in one local directory, so `spec_from_model_dir` is not called.
  Two fix-ups, each mirroring SGLang: a `qwen4_moe` or `qwen4` `model_type` is
  passed as `qwen4_exp` (SGLang's rename; Dynamo knows only `qwen4_exp`), and a
  Qwen processor file's `auto_map` is dropped when it names no
  `AutoImageProcessor` (Qwen4 names only its `AutoProcessor`; the image
  processor stays `Qwen2VLImageProcessorFast`). DeepSeek-V4.1 ships no processor
  file, so it resolves from `config.json` alone. The planner keeps only the image
  part of the spec: Dynamo's video settings are dropped. `deepseek_v41` has a
  planner only when SGLang builds its vision tower: `model_type` `deepseek_v41`,
  `vision_n_layers` (or `vision_config.num_hidden_layers`) above 0, and
  `language_model_only` not `true`; text-only DeepSeek-V4 has none.
- `minimax_m31`: the token ids of `]<]image[>[`, `]<]start of image[>[` and
  `]<]end of image[>[` from the tokenizer (as the strategy's `_token_id`),
  `patch_size` and `merge_size` from the image processor file (`image_processor`
  inside `processor_config.json` when there is no `preprocessor_config.json`),
  else transformers' `MiniMaxM3VLImageProcessor` defaults 14 and 2. A checkpoint
  whose text config declares `mrope_section` is an error: the strategy refuses
  its images. The rest is SGLang constants, kept in one place at the top of
  `mm_plan/minimax_m31.rs`, from
  `python/sglang/srt/multimodal/minimax_m3_media_processing.py`
  (`DEFAULT_IMAGE_LONG_SIDE` 2016, `MIN_SHORT_SIDE`, `MIN_LONG_SIDE_PIXEL`,
  `MAX_LONG_SIDE_PIXEL`, `MAX_ASPECT_RATIO`, `MAX_IMAGE_PIXELS`) and
  `token_space_mm_process/models/minimax_m3.py` (the token spellings).
- `kimi_k3`: no planner. Dynamo resolves Kimi-K3's spec, but its expansion
  spells each image's size in text tokens (`KimiK3Spec::size_tokens`, which the
  host must fill from the tiktoken tokenizer), the chat formatter does not render
  Kimi image chats with one placeholder per image, and the size policy is
  `Stored`. Planning Kimi needs all three, and a spec equality test.

Nothing on the engine side checks the router's expansion: the per-checkpoint
tests in `mm_plan/resolve.rs`, which resolve the checkpoints' real config files
in `tests/fixtures/mm_plan/` and compare with the specs in `specs.json` that the
parity sweep validated against SGLang's Python (about 145,000 sizes per
checkpoint, 1 to 65535 px), are the only thing that keeps the two in agreement.
The fixtures hold only the config files the resolver reads (`config.json`
without its `quantization_config`, the processor files, and MiniMax's
`added_tokens.json`). Checked: Qwen2.5-VL-7B, Qwen3-VL-2B, Qwen3-VL-235B-A22B,
Qwen3.5-0.8B, Qwen3.5-397B-A17B, Qwen3.6-35B-A3B, Qwen3.8-27B,
Qwen3.8-Flash-Next, Qwen4-35B-A3B, GLM-5.3-Flash, DeepSeek-V4.1-Flash and
MiniMax-M3.1-Flash; DeepSeek-V4-Flash, DeepSeek-V4-Pro, Kimi-K3, Kimi-K3.1-Pro
and Kimi-K2.5 resolve to no planner.

To add a family: add its row to `FAMILIES` (`mm_plan/resolve.rs`) with the
architectures of its SGLang strategy and the strategy's size policy; resolve its
spec (a Dynamo family through `spec_from_hf_configs`, matched in
`DynamoImageSpec::new`; otherwise its own `ImagePlanSpec` arm); render its image
chats with one placeholder per image (see `processor-model-parity`); add its
checkpoints to `tests/fixtures/mm_plan/` with the spec the parity sweep
validated.

### Image chats

`ChatFormatter::encode_image_chat_request` is the one call a host makes for a
chat with images. It needs `render` (the chat formatter), `tokenizer` (the
host's `TextTokenizer`, so the host encodes with the tokenizer it already
loaded) and `mm-plan` (the planner); a host that only renders uses
`encode_chat_request_with_images` (`render` + `tokenizer`) and does not build
the planner. The call:

1. declines a chat without an image part (`NoImages`), and one with a content
   part other than text or an inline image (`UnsupportedContent`): an inline
   image is `{"type": "image_url", "image_url": {"url": "data:..."}}` with no
   other key (`is_inline_image_part`; no `detail`, no `file` or video part, no
   remote URL). `check_image_chat` makes only this check, so a host can skip the
   call cheaply;
2. renders and encodes the chat with `encode_chat_request_with_images`, which
   renders image chats for DeepSeek-V4 and V4.1, GLM-5.3, MiniMax-M3 and Qwen3.8
   (`NotRendered` when the formatter does not render it or the render has no ids
   or no images, `Render` on an error);
3. decodes each image's base64 data URL (`UndecodableImage`);
4. plans the images with the `ImagePlanner` in placeholder order (`Plan` on a
   refusal).

`ImageChat::Expanded` holds the unexpanded `prompt_ids`, the expanded
`input_ids`, and per image (`PlannedImage`) its plan (the size the planner used,
the token count and, where the family computes one, the grid), its inclusive
offsets in `input_ids` and the BLAKE3 digest of its bytes.
`ImageChat::Declined` holds the `ImageChatDecline` and, for a chat declined after
it rendered (an empty render, `UndecodableImage` or `Plan`), the
`RenderedImageChat`: the unexpanded `prompt_ids` and the image sources in
placeholder order, so a host can route on them without rendering the chat again.
A host forwards a declined chat as sent.

For an expanded chat, a host sends the prefill engine (and a non-PD engine) the
chat as sent with `input_ids` set to `prompt_ids`, one placeholder per image; the
engine collects the images from `messages` and expands them itself. A host sends
the PD decode engine the same body without the inline image parts (those
`is_inline_image_part` accepts), with `input_ids` set to the expanded ids and
`image_sizes` to one `[width, height]` per image, in placeholder order, from
`PlannedImage::plan.size`. The expanded ids also give the host the request's
token count.

### Planning

Each `ImagePlan` carries the size the planner used, the token count and, where
the family computes one, the resized size and grid (`ImageGrid`); the
Dynamo-backed families leave the grid out.

`probe_image_size` reads the size PIL reports after SGLang's
`media_io.py::_load_image`: the header size of a PNG, JPEG, GIF, WebP or BMP,
with the sides swapped for EXIF orientations 5 to 8. The orientation comes from
the EXIF block, or from `tiff:Orientation` in the XMP packet when the EXIF block
has none, as `PIL.Image.getexif` reads it. `probe_stored_image_size` reads the
same header size without the orientation (`ImageSizePolicy::Stored`). Other
formats are rejected.

`MinimaxM31ImageSpec` mirrors `size_image` of the MiniMax-M3 token-space
strategy (`minimax_m3_media_processing.py::resize_images_for_request`):
`_compute_aligned_size` with the default long side or the per-image
`max_long_side_pixel`, then one run of `image_token_id` per image between the
start and end tokens. `plan_request` returns the expanded ids, and for each
image its resized size, grid, inclusive token offsets and the BLAKE3 digest of
its bytes.

`DynamoImageSpec` counts each image's tokens with Dynamo's `num_media_tokens`
from the probed size, then lays the prompt out with the family's
`layout_from_metadata`; for a family that reports it unsupported (Qwen-VL), with
`token_layout::layout_by_placeholder` on the spec's `image_token_id`. Only the
image token expands: `qwen_vl` expands `<|image_pad|>`, `glm5_next` `<|image|>`
(Dynamo refuses a prompt holding `video_token_id`), and the delimiters stay as
rendered. `deepseek_v41` expands each `<｜deepseek_image｜>` (`image_token_id`)
into the image's whole span, `h * (w + 1) + 2` copies of `image_token_id`: the
start, row separators and end carry the same id, so two adjacent images become
one run of that id and only the returned offsets tell them apart. The number of
images must equal the number of image tokens. Like Python's decoder, it refuses
an image above 2 x 89,478,485 pixels; Dynamo refuses a Qwen aspect ratio above
200, as Python does. A per-image `max_long_side_pixel` is an error. For
DeepSeek-V4.1-Flash, Dynamo refuses one size Python accepts (1 x 65535, too
narrow to fit its canvas); a host leaves such an image to the engine.
`DynamoImageSpec::spec` is the image part of the spec as JSON, for logs and for
comparing two specs.

## parser

```rust
ChatResponseProcessor::new(tool_parser, reasoning_parser, tools, tool_choice, uses_tool_call_structural_tag, parallel_tool_calls, choices)
    .with_reasoning_state(thinking)
    .process_stream(Stream<DecodedChatEvent>) -> Stream<ChatEvent>
split_reasoning(reasoning_parser, &options, text, token_ids) -> (reasoning, normal)
ReasoningStreamSplitter::new(reasoning_parser, options).split(text, token_ids)
tool_constraint(tool_parser, &dynamo_tool_choice(&tool_choice), &tools, parallel_tool_calls)
    -> Result<Option<ToolConstraint>, ProcessorError>
tool_call_stream(tool_parser, tool_choice, tools, uses_tool_call_structural_tag, Stream<chunk>) -> Stream<chunk>
parse_tool_calls(tool_parser, text, tools).await -> Result<(calls, normal), String>
dynamo_tool_parser_name(sglang_name) -> &str
```

`mod.rs` holds the events and the stream processor, `reasoning.rs` the
reasoning split, and `tools.rs` tool schemas, constraints and call deltas.
`src/think/models/` and `src/tool_call/models/` list the parser names SGLang
ports from Python because Dynamo's parsers split them differently; `src/think/`
is the port of SGLang's `BaseReasoningFormatDetector` they configure and
`src/tool_call/` of its `BaseFormatDetector`, both free of Dynamo so `openai`
needs no `parser` feature. `tests/reasoning_parity.rs` and the test in
`tool_call/models/mod.rs` check them against SGLang's `ReasoningParser` and
`FunctionCallParser`. To port another model, add `think/models/<model>.rs` or
`tool_call/models/<model>.rs` and its names in that `models/mod.rs`. A detector
that overrides the base splitting, as Kimi-K3's does, is its own `ThinkConfig`
variant. Tool detectors get the request's tools: Qwen3-Coder's types argument
values by their schemas. Kimi-K3's `auto` tool-call structural tag is in `openai/kimi_k3_tag.rs`;
`tests/fixtures/openai_parity/kimi-k3.json` checks it byte for byte.

Pass-through for parsing:
- Other reasoning parsers go through
  `ReasoningParserType::get_reasoning_parser_from_name` and
  `parse_reasoning_streaming_incremental`.
- Other tool parsers go through `apply_tool_calling_jail`. Decoded output is
  wrapped as OpenAI stream chunks only to feed the parser, then unwrapped into
  `ChatEvent`.

SGLang additions:
- **Parser names** from SGLang are mapped onto Dynamo's before construction,
  mirroring `parser/reasoning_parser.py` and
  `function_call/function_call_parser.py`.
- **Special tokens after a tool call** (qwen25 and glm47 terminators) are
  dropped.
- **`parallel_tool_calls=false`** keeps only the first call.
- **`tool_constraint`** turns `tool_choice` into the parser's structural tag,
  or a `json_schema` array of calls for `required` and named choices.

## openai

```rust
lower_completion(body, &headers, &settings, tokenizer) -> Result<(GenerateRequest, CompletionResponder), Unsupported>
lower_chat(body, &headers, &settings, &chat_model, render, tokenizer) -> Result<(GenerateRequest, ChatResponder), Unsupported>
responder.unary(items) / responder.stream_data(item) -> OpenAI JSON or SSE events
// item is Result<GenerateResponse, GenerateStreamError>; unary accepts a Vec of items
responder.stream_end() // after the transport receives [DONE]
```

SGLang-only: Python's OpenAI layer (`entrypoints/openai/`) over the engine's
`/generate`, for hosts that send generation there. Lowering returns the shared `sglang_api_types::api::v1::GenerateRequest`,
which hosts serialize to JSON at the transport boundary. It represents the
`GenerateReqInput` SGLang's handler would build. The responder turns `/generate`
output into the response SGLang's handler would return. Anything not reproduced
exactly is `Unsupported`, and the host sends it to the engine's own route.
`tests/openai_parity.rs` replays fixtures recorded by
`tests/scripts/generate_openai_parity.py`, which runs SGLang's handler on the
`/generate` output of a live engine, or on hand-written (`synthetic`) output.
Chat splits reasoning with `think/`, and serves only the parser names
`think/models/` ports.

Without a tool-call parser, a `required` or named `tool_choice` is constrained
by the JSON-schema array `get_json_schema_constraint` builds
(`openai/chat/tools.rs`), and the model's array comes back as `content`,
as SGLang returns it without a parser. A forced call or strict tools under a
tool-call parser or a chat encoding spec, and tool schemas with definitions
nested below their root, are `Unsupported`.

```rust
chat_model.deepseek_output(reasoning_parser, tool_call_parser)? // Option<&DeepSeekOutput>
    .for_request(&body, &default_kwargs, separate_reasoning, parse_tool_calls)? // DeepSeekOutputOptions
    .parser() // one per choice: .step(ids, finish) -> DeepSeekDelta
```

DeepSeek-V4 and V4.1 output is parsed by `deepseek_output.rs` instead, once a
DeepSeek parser is configured, as `serving_deepseek_recipe.py` does: the
engine's `output_ids` go through deepseek-recipe's `StreamProcessor`, which
recognizes `</think>` and the DSML tags by token id. It decodes with the
checkpoint tokenizer, which `ChatModel::for_formatter` attaches as
`ChatModel::deepseek`; without it the chat is `Unsupported`. The tests decode
with the tokenizers the fixtures pin, which
`tests/scripts/cache_deepseek_files.sh` caches.

## Host example

```rust
let (formatter, error) = select_chat_formatter(&ChatFormatterOptions { tokenizer_path, model_path, ..Default::default() });
let formatter = formatter.ok_or(error)?;
let thinking = formatter.resolve_thinking(&mut kwargs, tools_enabled, named_tool_choice);
let prompt = formatter.render_prompt(&request)?;
let ids = match prompt.encode_segments() {
    Some(segments) => tokenizer.encode_segments(&segments, false)?,
    None => tokenizer.encode(prompt.as_str(), false)?,
};
let events = ChatResponseProcessor::new(/* ... */).with_reasoning_state(thinking).process_stream(decoded);
```

```sh
cargo test --manifest-path rust/Cargo.toml -p sglang-processor --locked
```
