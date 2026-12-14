import unittest
from copy import deepcopy
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
]

TEMPLATE = (
    "{%- for m in messages -%}<|im_start|>{{ m.role }}\n"
    "{%- if m.content is string %}{{ m.content }}{% else %}"
    "{%- for part in m.content %}{% if part.type == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>"
    "{%- elif part.type == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
    "{%- else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n"
    "{%- endfor %}<|im_start|>assistant\n"
)


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = "user assistant system tool what is this and a cat dog both ? sys".split()
    vocab = {"[UNK]": 0, **{word: i + 1 for i, word in enumerate(words)}}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def _serving(test, *, mm_processor, reorders_tool_results=False):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    test.addCleanup(reset_context)
    args = ServerArgs(model_path="dummy")
    publish(args, role="tokenizer")
    tokenizer = _tokenizer()
    manager = SimpleNamespace(
        model_path="dummy",
        served_model_name="dummy",
        server_args=args,
        tokenizer=tokenizer,
        mm_processor=mm_processor,
        model_config=SimpleNamespace(
            is_multimodal=True,
            vocab_size=len(tokenizer),
            context_len=32768,
            hf_config=SimpleNamespace(
                model_type="qwen3_vl",
                architectures=["Qwen3VLForConditionalGeneration"],
                to_dict=lambda: {},
            ),
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(args, name),
        lora_registry=None,
        generate_request=None,
        create_abort_task=lambda request: None,
    )
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format="openai",
        reasoning_config=None,
        force_reasoning=False,
        python_chat_template=None,
        jinja_template_may_reorder_tool_results=reorders_tool_results,
    )
    return OpenAIServingChat(manager, template_manager)


def _token_space():
    from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
        TokenSpaceSGLangProcessor,
    )

    return TokenSpaceSGLangProcessor.__new__(TokenSpaceSGLangProcessor)


def _image(url, **options):
    return {"type": "image_url", "image_url": {"url": url, **options}}


def _calls(*names):
    return [
        {"id": name, "type": "function", "function": {"name": name, "arguments": "{}"}}
        for name in names
    ]


BODY = dict(
    model="dummy",
    messages=[
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this ?"},
                _image("https://example.com/a.png", detail="high"),
            ],
        },
        {"role": "assistant", "content": "a cat"},
        {
            "role": "user",
            "content": [
                _image("data:image/png;base64,AAAA"),
                {"type": "text", "text": "and this ?"},
            ],
        },
    ],
)


class TestJinjaInputIdsImages(CustomTestCase):
    def _process(self, chat, body, **fields):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        request = ChatCompletionRequest(**deepcopy(body), **fields)
        return chat._process_messages(request, True)

    def _image_token(self, chat):
        return chat.tokenizer_manager.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def test_input_ids_take_the_images_the_engine_render_takes(self):
        chat = _serving(self, mm_processor=_token_space())
        self.assertTrue(chat.collects_input_ids_images)
        self.assertTrue(chat.supports_image_input_ids)
        rendered = self._process(chat, BODY)
        self.assertEqual(rendered.prompt_ids.count(self._image_token(chat)), 2)
        routed = self._process(chat, BODY, input_ids=list(rendered.prompt_ids))
        self.assertEqual(routed.prompt_ids, rendered.prompt_ids)
        self.assertEqual(
            [(image.url, image.detail) for image in routed.image_data],
            [(image.url, image.detail) for image in rendered.image_data],
        )
        self.assertEqual(
            [image.url for image in routed.image_data],
            ["https://example.com/a.png", "data:image/png;base64,AAAA"],
        )
        self.assertEqual(routed.image_data[0].detail, "high")
        self.assertIsNone(routed.video_data)
        self.assertIsNone(routed.audio_data)

    def test_reordered_tool_results_keep_the_render_order(self):
        chat = _serving(self, mm_processor=_token_space(), reorders_tool_results=True)
        body = dict(
            model="dummy",
            messages=[
                {"role": "user", "content": "both ?"},
                {"role": "assistant", "content": "", "tool_calls": _calls("a", "b")},
                {
                    "role": "tool",
                    "tool_call_id": "b",
                    "content": [_image("https://example.com/b.png")],
                },
                {
                    "role": "tool",
                    "tool_call_id": "a",
                    "content": [_image("https://example.com/a.png")],
                },
            ],
        )
        rendered = self._process(chat, body)
        routed = self._process(chat, body, input_ids=list(rendered.prompt_ids))
        self.assertEqual(
            [image.url for image in routed.image_data],
            [image.url for image in rendered.image_data],
        )
        self.assertEqual(
            [image.url for image in routed.image_data],
            ["https://example.com/a.png", "https://example.com/b.png"],
        )

    def test_text_chats_and_other_processors_keep_todays_path(self):
        text = dict(model="dummy", messages=[{"role": "user", "content": "hi"}])
        chat = _serving(self, mm_processor=_token_space())
        self.assertIsNone(self._process(chat, text, input_ids=[1, 2]).image_data)

        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

        legacy = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        for mm_processor in (None, legacy):
            with self.subTest(mm_processor=type(mm_processor).__name__):
                chat = _serving(self, mm_processor=mm_processor)
                self.assertTrue(chat.collects_input_ids_images)
                self.assertFalse(chat.supports_image_input_ids)
                routed = self._process(chat, BODY, input_ids=[1, 2, 3])
                self.assertIsNone(routed.image_data)
                self.assertEqual(routed.prompt_ids, [1, 2, 3])

    def test_conversation_templates_do_not_collect(self):
        chat = _serving(self, mm_processor=_token_space())
        chat.template_manager.chat_template_name = "chatml"
        self.assertFalse(chat.collects_input_ids_images)
        self.assertFalse(chat.supports_image_input_ids)
        routed = self._process(chat, BODY, input_ids=[1, 2, 3])
        self.assertIsNone(routed.image_data)

    def test_video_with_input_ids_is_rejected(self):
        chat = _serving(self, mm_processor=_token_space())
        body = deepcopy(BODY)
        body["messages"][1]["content"].append(
            {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}
        )
        with self.assertRaisesRegex(ValueError, "video or audio"):
            self._process(chat, body, input_ids=[1, 2, 3])



def _minimax(apply_exif_orientation=True):
    from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor

    cls = type(
        "Processor",
        (MiniMaxM3VLProcessor,),
        {"apply_exif_orientation": apply_exif_orientation},
    )
    return cls.__new__(cls)


def _sizes_body(sizes, *, input_ids=(1, 2, 3)):
    body = deepcopy(BODY)
    body["messages"][1]["content"][1]["image_url"]["max_long_side_pixel"] = 448
    for part in (body["messages"][1]["content"][1], body["messages"][3]["content"][0]):
        part["image_url"]["url"] = "data:,"
    body["image_sizes"] = sizes
    if input_ids is not None:
        body["input_ids"] = list(input_ids)
    return body


class TestInputIdsImageSizes(CustomTestCase):
    def _process(self, chat, body, *, mode="decode"):
        from unittest.mock import patch

        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        request = ChatCompletionRequest(**deepcopy(body))
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=mode),
        ):
            return chat._process_messages(request, True)

    def test_sizes_follow_the_loader_orientation_rule(self):
        from sglang.srt.multimodal.media_io import ImageSize, holds_image_sizes

        for transposes, second in ((True, (200, 300)), (False, (300, 200))):
            with self.subTest(apply_exif_orientation=transposes):
                chat = _serving(self, mm_processor=_minimax(transposes))
                self.assertTrue(chat.supports_image_sizes)
                routed = self._process(chat, _sizes_body([[640, 480], [300, 200, 6]]))
                self.assertTrue(holds_image_sizes(routed.image_data))
                self.assertEqual(
                    [(size.width, size.height) for size in routed.image_data],
                    [(640, 480), second],
                )
                self.assertTrue(
                    all(isinstance(size, ImageSize) for size in routed.image_data)
                )
                self.assertEqual(
                    [
                        (size.options.url, size.options.detail, size.options.max_long_side_pixel)
                        for size in routed.image_data
                    ],
                    [("data:,", "high", 448), ("data:,", "auto", None)],
                )
                self.assertEqual(routed.prompt_ids, [1, 2, 3])
        chat = _serving(self, mm_processor=_minimax())
        for orientation in (1, 2, 3, 4):
            routed = self._process(
                chat, _sizes_body([[640, 480], [300, 200, orientation]])
            )
            self.assertEqual(
                (routed.image_data[1].width, routed.image_data[1].height), (300, 200)
            )

    def test_requests_the_engine_cannot_serve_are_rejected(self):
        good = [[640, 480], [300, 200]]
        minimax = _serving(self, mm_processor=_minimax())
        cases = [
            ("not a decode engine", minimax, _sizes_body(good), "prefill", "decode engine"),
            ("token space", _serving(self, mm_processor=_token_space()), _sizes_body(good), "decode", "not supported"),
            ("undeclared processor", _serving(self, mm_processor=None), _sizes_body(good), "decode", "not supported"),
            ("no input_ids", minimax, _sizes_body(good, input_ids=None), "decode", "requires input_ids"),
            ("too few entries", minimax, _sizes_body(good[:1]), "decode", "1 entries for 2 images"),
            ("too many entries", minimax, _sizes_body(good * 2), "decode", "4 entries for 2 images"),
            ("short entry", minimax, _sizes_body([[640], [300, 200]]), "decode", "must be"),
            ("long entry", minimax, _sizes_body([[640, 480, 1, 1], [300, 200]]), "decode", "must be"),
            ("zero side", minimax, _sizes_body([[0, 480], [300, 200]]), "decode", "positive"),
            ("orientation", minimax, _sizes_body([[640, 480, 9], [300, 200]]), "decode", "orientation"),
        ]
        for name, chat, body, mode, message in cases:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, message):
                    self._process(chat, body, mode=mode)
        from pydantic import ValidationError

        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        for sizes in ([[640.0, 480], [300, 200]], [[True, 480], [300, 200]], [640, 480]):
            with self.subTest(sizes=sizes), self.assertRaises(ValidationError):
                ChatCompletionRequest(**_sizes_body(sizes))


if __name__ == "__main__":
    unittest.main()
