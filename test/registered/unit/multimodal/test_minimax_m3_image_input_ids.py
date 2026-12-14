import asyncio
import base64
import copy
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.hf_transformers import get_config, get_processor
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.media_io import holds_image_sizes
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

CHECKPOINTS = {
    "MiniMaxAI/MiniMax-M3.1-Flash": "262ae6830934f3512211081b8a3f16425b93a239",
    "MiniMaxAI/MiniMax-M3": "d95e30cb912fe3021bb9c2ba66a8ce60b6c937a9",
}
ORIENTATION = 0x0112
IDENTITY_FIELDS = ("hash", "pad_value", "identity", "pad_values")
XMP = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf='
    b'"http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description '
    b'xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/>'
    b"</rdf:RDF></x:xmpmeta>"
)


def _snapshot(repo, revision):
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            repo,
            revision=revision,
            allow_patterns=["*.json", "*.jinja", "*.txt", "*.py"],
        )
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"{repo} is not available: {error}")


def _encode(width, height, *, fmt="PNG", seed=0, orientation=None, xmp=None):
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    options = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[ORIENTATION] = orientation
        options["exif"] = exif
    if xmp is not None:
        options["xmp"] = xmp
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def _url(data, fmt="png"):
    return f"data:image/{fmt};base64," + base64.b64encode(data).decode()


def _image(data, fmt="png", **options):
    return {"type": "image_url", "image_url": {"url": _url(data, fmt), **options}}


def _text(text):
    return {"type": "text", "text": text}


def _stored_size(data):
    image = Image.open(io.BytesIO(data))
    orientation = image.getexif().get(ORIENTATION, 1)
    size = [image.width, image.height]
    return size if orientation == 1 else [*size, orientation]


def _image_urls(body):
    for message in body["messages"]:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == "image_url":
                    yield part


def _decode_body(body, input_ids, prompt_order):
    decode = copy.deepcopy(body)
    for part in _image_urls(decode):
        part["image_url"]["url"] = "data:,"
    decode["input_ids"] = input_ids
    decode["image_sizes"] = [
        _stored_size(base64.b64decode(url.split(",", 1)[1])) for url in prompt_order
    ]
    return decode


def _serving_chat(args, path, hf_config, tokenizer, mm_processor):
    manager = SimpleNamespace(
        model_path=path,
        served_model_name="m",
        server_args=args,
        tokenizer=tokenizer,
        processor=None,
        mm_processor=mm_processor,
        model_config=SimpleNamespace(
            is_multimodal=True,
            vocab_size=len(tokenizer),
            context_len=1 << 20,
            hf_config=hf_config,
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(args, name),
        lora_registry=None,
        generate_request=None,
        create_abort_task=lambda request: None,
    )
    template_manager = TemplateManager()
    template_manager.load_chat_template(manager, None, path)
    return OpenAIServingChat(manager, template_manager)


class _Engine:
    def __init__(self, path, image_config=None):
        reset_context()
        mm_process_config = {"image": image_config} if image_config else {}
        self.args = ServerArgs(
            model_path=path, device="cpu", mm_process_config=mm_process_config
        )
        publish(self.args, role="tokenizer")
        self.hf_config = get_config(path, trust_remote_code=False)
        processor = get_processor(path, trust_remote_code=False)
        self.mm = MiniMaxM3VLProcessor(
            self.hf_config, self.args, processor, "default", skip_mm_pool=True
        )
        self.chat = _serving_chat(
            self.args, path, self.hf_config, processor.tokenizer, self.mm
        )

    def _render(self, body, **fields):
        request = ChatCompletionRequest(**copy.deepcopy(body), **fields)
        return self.chat._process_messages(request, True)

    def _process(self, obj):
        if holds_image_sizes(obj.image_data):
            output = self.mm.process_image_sizes(
                input_ids=obj.input_ids, images=obj.image_data
            )
        else:
            prompt = (
                obj.input_ids
                if self.mm.prefer_tokenized_input and obj.input_ids is not None
                else (obj.text or obj.input_ids)
            )
            output = asyncio.run(
                self.mm.process_mm_data_async(
                    image_data=obj.image_data,
                    audio_data=None,
                    input_text=prompt,
                    request_obj=obj,
                )
            )
        self.mm.finalize_cache_identities(output)
        return output

    def ordinary(self, body):
        rendered = self._render(body)
        kind, prompt = self.chat._engine_prompt(rendered, True)
        obj = GenerateReqInput(**{kind: prompt}, image_data=rendered.image_data)
        return rendered.prompt_ids, self._process(obj)

    def routed(self, body, input_ids):
        rendered = self._render(body, input_ids=input_ids)
        return self._process(
            GenerateReqInput(input_ids=rendered.prompt_ids, image_data=rendered.image_data)
        )

    def decode(self, body, input_ids):
        prompt_order = [
            image.url for image in self._render(body, input_ids=input_ids).image_data
        ]
        disagg = SimpleNamespace(disaggregation_mode="decode")
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.get_disagg",
            return_value=disagg,
        ):
            rendered = self._render(_decode_body(body, input_ids, prompt_order))
        return self._process(
            GenerateReqInput(input_ids=rendered.prompt_ids, image_data=rendered.image_data)
        )


def _same(left, right):
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (
            isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and torch.equal(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    return left == right


def _chats():
    long_text = " ".join(f"word{i}" for i in range(3000))
    png = lambda w, h, seed=0: _image(_encode(w, h, seed=seed))
    yield "one", [{"role": "user", "content": [_text("What is this?"), png(640, 480)]}]
    yield "several", [
        {
            "role": "user",
            "content": [png(5, 3, 1), _text("and"), png(1024, 768, 2), png(28, 28, 3)],
        }
    ]
    yield "multi_turn", [
        {"role": "user", "content": [png(1920, 1080, 4), _text("Describe it.")]},
        {"role": "assistant", "content": "A field."},
        {"role": "user", "content": [_text("And this?"), png(300, 2000, 5)]},
    ]
    yield "after_long_text", [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [_text(long_text), png(1, 1, 6)]},
    ]
    yield "large", [{"role": "user", "content": [png(6000, 4500, 7), _text("Count.")]}]
    yield "extreme_aspect", [
        {"role": "user", "content": [png(5000, 25, 8), png(30, 5900, 9)]}
    ]
    yield "jpeg", [
        {
            "role": "user",
            "content": [_image(_encode(800, 600, fmt="JPEG", seed=10), "jpeg")],
        }
    ]
    yield "exif_orientations", [
        {
            "role": "user",
            "content": [
                _image(
                    _encode(900, 400, fmt="JPEG", seed=o, orientation=o), "jpeg"
                )
                for o in range(1, 9)
            ],
        }
    ]
    yield "xmp_orientation", [
        {
            "role": "user",
            "content": [_image(_encode(700, 300, fmt="JPEG", xmp=XMP), "jpeg")],
        }
    ]
    yield "max_long_side_pixel", [
        {
            "role": "user",
            "content": [
                _image(_encode(4000, 3000, seed=11), max_long_side_pixel=112),
                _image(_encode(1000, 700, seed=12), max_long_side_pixel=448),
                _image(_encode(5000, 200, seed=13), max_long_side_pixel=3584),
                _image(_encode(60, 40, seed=14), max_long_side_pixel=1008),
                _image(_encode(640, 480, seed=15)),
            ],
        }
    ]
    yield "tool_results_out_of_order", [
        {"role": "user", "content": "Look at both."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": [png(400, 300, 16)]},
        {"role": "tool", "tool_call_id": "a", "content": [png(200, 900, 17)]},
    ]


REJECTED = {
    "aspect_ratio": [_image(_encode(5000, 20, seed=20))],
    "bad_max_long_side_pixel": [_image(_encode(500, 500), max_long_side_pixel=100)],
    "max_long_side_pixel_too_large": [
        _image(_encode(500, 500), max_long_side_pixel=3612)
    ],
}


class _CheckpointCase(CustomTestCase):
    image_config = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engines = {
            repo: _Engine(_snapshot(repo, revision), cls.image_config)
            for repo, revision in CHECKPOINTS.items()
        }

    def setUp(self):
        for engine in self.engines.values():
            publish(engine.args, role="tokenizer")

    def assert_same_output(self, ordinary, other, *, features):
        self.assertEqual(list(ordinary.input_ids), list(other.input_ids))
        for name in MultimodalProcessorOutput.__struct_fields__:
            if name not in ("input_ids", "mm_items"):
                self.assertTrue(
                    _same(getattr(ordinary, name), getattr(other, name)), name
                )
        self.assertEqual(len(ordinary.mm_items), len(other.mm_items))
        for expected, item in zip(ordinary.mm_items, other.mm_items):
            for name in MultimodalDataItem.__struct_fields__:
                if name in IDENTITY_FIELDS or (name == "feature" and not features):
                    continue
                self.assertTrue(
                    _same(getattr(expected, name), getattr(item, name)), name
                )

    def check_chat(self, engine, messages):
        body = {"model": "m", "messages": messages}
        input_ids, ordinary = engine.ordinary(body)
        image_token = engine.mm.IM_TOKEN_ID
        self.assertEqual(
            input_ids.count(image_token), len(list(_image_urls(body)))
        )
        self.assert_same_output(
            ordinary, engine.routed(body, input_ids), features=True
        )
        decoded = engine.decode(body, input_ids)
        self.assert_same_output(ordinary, decoded, features=False)
        for item in decoded.mm_items:
            self.assertIsNone(item.feature)
            self.assertIsNone(item.precomputed_embeddings)
            self.assertIsNotNone(item.identity)
        return body, input_ids, decoded


class TestMiniMaxImageInputIds(_CheckpointCase):
    def test_every_path_returns_the_ordinary_ids_and_items(self):
        for repo, engine in self.engines.items():
            publish(engine.args, role="tokenizer")
            for name, messages in _chats():
                with self.subTest(repo=repo, chat=name):
                    self.check_chat(engine, messages)

    def test_rejected_sizes_fail_the_same_way(self):
        for repo, engine in self.engines.items():
            publish(engine.args, role="tokenizer")
            for name, content in REJECTED.items():
                with self.subTest(repo=repo, case=name):
                    body = {"model": "m", "messages": [{"role": "user", "content": content}]}
                    rendered = engine._render(body)
                    with self.assertRaises(ValueError) as ordinary:
                        engine.ordinary(body)
                    with self.assertRaises(ValueError) as decoded:
                        engine.decode(body, rendered.prompt_ids)
                    self.assertIn(str(decoded.exception), str(ordinary.exception))

    def test_decode_identities_are_fresh_per_request(self):
        engine = self.engines["MiniMaxAI/MiniMax-M3.1-Flash"]
        publish(engine.args, role="tokenizer")
        content = [_image(_encode(640, 480)), _image(_encode(640, 480))]
        body = {"model": "m", "messages": [{"role": "user", "content": content}]}
        input_ids, ordinary = engine.ordinary(body)
        first = engine.decode(body, input_ids)
        second = engine.decode(body, input_ids)
        items = first.mm_items + second.mm_items
        identities = [item.identity for item in items]
        self.assertEqual(len(set(identities)), len(identities))
        pad_values = [value for item in items for value in item.pad_values]
        self.assertEqual(len(set(pad_values)), len(pad_values))
        for item in ordinary.mm_items:
            item.set_pad_value()
        self.assertEqual(
            ordinary.mm_items[0].identity, ordinary.mm_items[1].identity
        )
        self.assertFalse(set(identities) & {item.identity for item in ordinary.mm_items})
        again = engine.ordinary(body)[1]
        for item in again.mm_items:
            item.set_pad_value()
        self.assertEqual(
            [item.identity for item in again.mm_items],
            [item.identity for item in ordinary.mm_items],
        )

    def test_ids_branch_calls_the_image_processor_like_the_ordinary_path(self):
        for repo, engine in self.engines.items():
            publish(engine.args, role="tokenizer")
            image_processor = engine.mm._processor.image_processor
            real = type(image_processor).__call__
            calls = []

            def spy(processor, *args, **kwargs):
                images = args[0] if args else kwargs["images"]
                calls.append({k: v for k, v in kwargs.items() if k != "images"})
                return real(processor, images, **calls[-1])

            body = {
                "model": "m",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            _image(_encode(1024, 768)),
                            _image(_encode(300, 500, seed=1), max_long_side_pixel=224),
                        ],
                    }
                ],
            }
            with self.subTest(repo=repo), patch.object(
                type(image_processor), "__call__", spy
            ), patch.object(
                type(engine.mm), "_fast_image_processor_device", return_value="cpu"
            ):
                input_ids, ordinary = engine.ordinary(body)
                routed = engine.routed(body, input_ids)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0], calls[1])
                self.assertEqual(calls[0]["device"], "cpu")
                self.assert_same_output(ordinary, routed, features=True)


class TestMiniMaxImageInputIdsWithMaxPixels(_CheckpointCase):
    image_config = {"max_pixels": 200704}

    def test_server_max_pixels_applies_to_every_path(self):
        for repo, engine in self.engines.items():
            publish(engine.args, role="tokenizer")
            self.assertEqual(engine.mm.image_config, self.image_config)
            for name, messages in _chats():
                if name in ("large",):
                    continue
                with self.subTest(repo=repo, chat=name):
                    self.check_chat(engine, messages)


if __name__ == "__main__":
    unittest.main()
