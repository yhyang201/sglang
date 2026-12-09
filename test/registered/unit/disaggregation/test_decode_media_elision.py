import functools
import itertools
import re
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.decode_media_elision import (
    DecodeMediaElisionGuard,
    is_media_elided,
    media_placeholder_token_ids,
)
from sglang.srt.disaggregation.kv_events import BlockStored
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.common import backup_kv_cache, match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

TEXT = 11
IM_START, IM_END, IM_TOKEN, VIDEO_TOKEN = 198, 199, 200, 201
MINIMAX_IDS = frozenset({IM_TOKEN, VIDEO_TOKEN})


class _Tokenizer:
    def convert_ids_to_tokens(self, ids):
        return [f"<tok{i}>" for i in ids]


_HF_PROCESSOR = SimpleNamespace(tokenizer=_Tokenizer())


def _processor(**kwargs):
    return SimpleNamespace(mm_tokens=MultimodalSpecialTokens(**kwargs).build(_HF_PROCESSOR))


def _elided_ids(num_images=2, image_tokens=16, length=64):
    ids = [TEXT] * 4
    for _ in range(num_images):
        ids += [IM_START] + [IM_TOKEN] * image_tokens + [IM_END] + [TEXT] * 2
    return array("q", ids + [TEXT] * (length - len(ids)))


def _req(ids, *, rid="r", salt="team-a", seed=7):
    return Req(rid, None, ids, SamplingParams(), cache_salt=salt, filler_seed=seed)


def _image(value, start, size):
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=torch.full((1, 2), value, dtype=torch.float32),
        offsets=[(start, start + size - 1)],
    )
    item.set_pad_value()
    return item


def _decode_reqs(guard, ids, count, **kwargs):
    reqs = [_req(ids[:], **kwargs) for _ in range(count)]
    for req in reqs:
        guard.bind(req)
    return reqs


class TestMediaPlaceholderTokenIds(CustomTestCase):
    def test_families_expose_their_placeholder_ids(self):
        cases = {
            "minimax_m3_vl": (
                _processor(
                    image_token="<image>",
                    image_token_id=IM_TOKEN,
                    video_token="<video>",
                    video_token_id=VIDEO_TOKEN,
                ),
                MINIMAX_IDS,
            ),
            "deepseek_v41": (
                _processor(image_token="<tok90>", image_token_id=90),
                frozenset({90}),
            ),
            "kimi_k3": (
                _processor(
                    image_token="<|media_pad|>",
                    image_token_id=91,
                    image_token_regex=re.compile(r"(?:<\|media_pad\|>)+"),
                ),
                frozenset({91}),
            ),
            "qwen_vl": (
                _processor(
                    image_token="<|vision_start|><|image_pad|><|vision_end|>",
                    image_token_id=92,
                    image_token_regex=re.compile(r"<\|image_pad\|>|<image>"),
                    video_token_id=93,
                    audio_token_id=None,
                ),
                frozenset({92, 93}),
            ),
            "glm4v": (
                _processor(
                    image_token="<|image|>",
                    image_token_id=94,
                    video_token="<|video|>",
                    video_token_id=94,
                ),
                frozenset({94}),
            ),
        }
        for family, (processor, expected) in cases.items():
            with self.subTest(family=family):
                self.assertEqual(media_placeholder_token_ids(processor), expected)

    def test_unknown_placeholders_cannot_be_ruled_out(self):
        cases = {
            "no processor": None,
            "no mm_tokens": SimpleNamespace(mm_tokens=None),
            "token string without id": _processor(
                image_token="<image>", image_token_id=95, audio_token="<audio>"
            ),
            "regex without id": SimpleNamespace(
                mm_tokens=MultimodalSpecialTokens(
                    video_token_regex=re.compile("<video>")
                )
            ),
            "no ids at all": SimpleNamespace(mm_tokens=MultimodalSpecialTokens()),
            "non-integer id": SimpleNamespace(
                mm_tokens=MultimodalSpecialTokens(image_token_id=[95, 96])
            ),
        }
        for label, processor in cases.items():
            with self.subTest(case=label):
                self.assertIsNone(media_placeholder_token_ids(processor))


class TestIsMediaElided(CustomTestCase):
    def test_prompt_ids_decide_only_without_media(self):
        text = array("q", [TEXT, IM_START, IM_END, TEXT])
        cases = (
            ("expanded image", _elided_ids(), False, True),
            ("single video placeholder", array("q", [TEXT, VIDEO_TOKEN]), False, True),
            ("padded sentinel", array("q", [TEXT, MM_PAD_SHIFT_VALUE + 3]), False, True),
            ("text and media frame tokens", text, False, False),
            ("empty prompt", array("q"), False, False),
            ("media reached the engine", _elided_ids(), True, False),
            ("plain list ids", [TEXT, IM_TOKEN], False, True),
        )
        for label, ids, has_media, expected in cases:
            with self.subTest(case=label):
                self.assertEqual(
                    is_media_elided(
                        input_ids=ids,
                        has_media=has_media,
                        placeholder_token_ids=MINIMAX_IDS,
                    ),
                    expected,
                )

    def test_unknown_placeholders_fail_closed(self):
        self.assertTrue(
            is_media_elided(
                input_ids=array("q", [TEXT]), has_media=False, placeholder_token_ids=None
            )
        )
        self.assertFalse(
            is_media_elided(
                input_ids=array("q", [TEXT]), has_media=True, placeholder_token_ids=None
            )
        )


class TestDecodeMediaElisionGuard(CustomTestCase):
    def test_elided_request_gets_a_namespace_of_its_own(self):
        guard = DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS)
        first, retry = _decode_reqs(guard, _elided_ids(), 2)
        text = _req(array("q", [TEXT] * 64))
        guard.bind(text)

        for req in (first, retry):
            self.assertIsNotNone(req.media_elided_identity)
            self.assertTrue(req.cache_salt.startswith("sglang-mm-v1:"))
            self.assertEqual(req._user_cache_salt, "team-a")
            self.assertFalse(req.resumable_by_rebootstrap)
        self.assertNotEqual(first.cache_salt, retry.cache_salt)
        self.assertIsNone(text.media_elided_identity)
        self.assertEqual(text.cache_salt, "team-a")
        self.assertTrue(text.resumable_by_rebootstrap)

        salt = first.cache_salt
        first.bind_multimodal_cache_namespace(cache_page_size=16)
        self.assertEqual(first.cache_salt, salt)
        forged = _req(_elided_ids(), salt=salt)
        self.assertNotEqual(forged.cache_salt, salt)

    def test_request_with_media_is_not_elided(self):
        guard = DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS)
        item = _image(1, 16, 16)
        ids = array("q", [TEXT] * 48)
        ids[16:32] = array("q", item.padding_sequence(16))
        req = _req(ids)
        req.extend_image_inputs(MultimodalInputs(mm_items=[item]))
        salt = req.cache_salt
        guard.bind(req)
        self.assertIsNone(req.media_elided_identity)
        self.assertEqual(req.cache_salt, salt)

    def test_ranks_agree_and_restarts_do_not(self):
        ranks = [DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS) for _ in range(2)]
        salts = [
            [req.cache_salt for req in _decode_reqs(guard, _elided_ids(), 3)]
            for guard in ranks
        ]
        self.assertEqual(salts[0], salts[1])
        self.assertEqual(len(set(salts[0])), 3)

        restarted = DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS)
        after_restart = _decode_reqs(restarted, _elided_ids(), 1, seed=8)[0]
        self.assertNotIn(after_restart.cache_salt, salts[0])

    def test_fail_closed_guard_isolates_every_request_without_media(self):
        guard = DecodeMediaElisionGuard.from_processor(None)
        (text,) = _decode_reqs(guard, array("q", [TEXT] * 8), 1)
        self.assertIsNotNone(text.media_elided_identity)
        self.assertFalse(text.resumable_by_rebootstrap)

    def test_retraction_cannot_recompute_an_elided_request(self):
        guard = DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS)
        (req,) = _decode_reqs(guard, _elided_ids(), 1)
        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        for backend in ("host_pool", "cpu_tensor"):
            with self.subTest(backend=backend):
                self.assertFalse(
                    backup_kv_cache(req, None, None, allocator, backend)
                )


def _stub_scheduler(mode, guard):
    scheduler = MagicMock()
    scheduler.enable_session_radix_cache = False
    scheduler.disaggregation_mode = mode
    scheduler.media_elision_guard = guard
    scheduler.validate_dllm_request.return_value = None
    scheduler._validate_bidir_prompt_cut.return_value = None
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler._lacks_decode_peer.return_value = False
    scheduler.uocr_runtime = None
    scheduler.max_req_input_len = 1 << 20
    scheduler._handle_generate_request = functools.partial(
        Scheduler._handle_generate_request, scheduler
    )
    return scheduler


def _tokenized_request():
    return MagicMock(
        session_params=None,
        session_id=None,
        input_embeds=None,
        mm_inputs=None,
        bootstrap_port=1,
        pp_prefetch_ticketed=False,
        return_logprob=False,
        logprob_start_len=-1,
        token_ids_logprob_rows=None,
        return_routed_experts=False,
    )


class TestSchedulerBindsOnDecodeOnly(CustomTestCase):
    def setUp(self):
        super().setUp()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_only_a_decode_engine_isolates_an_image_free_prompt(self):
        for mode, elided in (
            (DisaggregationMode.DECODE, True),
            (DisaggregationMode.PREFILL, False),
            (DisaggregationMode.NULL, False),
        ):
            with self.subTest(mode=mode):
                guard = DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS)
                scheduler = _stub_scheduler(mode, guard)
                req = _req(_elided_ids())
                scheduler._create_generation_req.return_value = req
                with (
                    patch(
                        "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
                        return_value=1,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler.validate_input_length",
                        return_value=None,
                    ),
                    patch("sglang.srt.managers.scheduler.get_serving"),
                    patch("sglang.srt.managers.scheduler.get_disagg"),
                    patch("sglang.srt.managers.scheduler.get_exec"),
                    patch("sglang.srt.managers.scheduler.get_device") as get_device,
                    patch("sglang.srt.managers.scheduler.get_parallel"),
                ):
                    get_device.return_value.mlx_enable_sampling = False
                    Scheduler.handle_generate_request(scheduler, _tokenized_request())
                self.assertEqual(req.media_elided_identity is not None, elided)
                self.assertEqual(req.cache_salt != "team-a", elided)


class TestElidedPrefixIsolation(UnifiedRadixCacheFixtures, CustomTestCase):
    def _trees(self):
        full, swa, mamba = ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA
        return itertools.product(
            ("python", "rust"),
            (
                ((full,), {}),
                ((full, swa), dict(sliding_window_size=16)),
                ((full, mamba), dict(enable_mamba_extra_buffer=True)),
            ),
        )

    def test_no_request_shares_an_elided_prefix(self):
        guard = DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS)
        prompt = _elided_ids(num_images=2, image_tokens=16, length=48)
        longer = _elided_ids(num_images=2, image_tokens=16, length=80)
        for backend, (components, options) in self._trees():
            self.cfg = CacheConfig(
                page_size=16,
                components=components,
                kv_size=512,
                max_context_len=80,
                **options,
            )
            with patch(
                "sglang.test.kits.unified_radix_cache.fixtures.get_device",
                return_value="cpu",
            ):
                cache, allocator, pool = build_fixture(
                    self.cfg, tree_core_backend=backend
                )
            (cached,) = _decode_reqs(guard, prompt, 1)
            self._insert(
                cache, allocator, pool, list(prompt), cache_salt=cached.cache_salt
            )
            text = _req(prompt[:])
            self._insert(cache, allocator, pool, list(prompt), cache_salt=text.cache_salt)

            same_identity = _req(longer[:])
            same_identity.mark_media_elided(cached.media_elided_identity)
            (other_image,) = _decode_reqs(guard, longer, 1)
            for label, req, expected in (
                ("same identity", same_identity, 48),
                ("same ids, other elided request", other_image, 0),
                ("same ids, text request", _req(longer[:]), 48),
            ):
                with self.subTest(backend=backend, tree=components[-1], case=label):
                    hit = match_kv_cache(req, cache, req.origin_input_ids)
                    self.assertEqual(hit.device_prefix_len, expected)

            fresh_cache, fresh_allocator, fresh_pool = self._fresh(backend)
            self._insert(
                fresh_cache, fresh_allocator, fresh_pool, list(prompt), cache_salt="team-a"
            )
            (elided,) = _decode_reqs(guard, longer, 1)
            with self.subTest(backend=backend, tree=components[-1], case="text first"):
                hit = match_kv_cache(elided, fresh_cache, elided.origin_input_ids)
                self.assertEqual(hit.device_prefix_len, 0)

    def _fresh(self, backend):
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            return build_fixture(self.cfg, tree_core_backend=backend)

    def test_kv_events_publish_elided_blocks_under_their_namespace(self):
        guard = DecodeMediaElisionGuard(placeholder_token_ids=MINIMAX_IDS)
        prompt = _elided_ids(num_images=2, image_tokens=16, length=48)
        for dynamo_format in (False, True):
            with self.subTest(dynamo_format=dynamo_format):
                stored = {}
                reqs = {
                    "text": _req(prompt[:]),
                    "first": _decode_reqs(guard, prompt, 1)[0],
                    "second": _decode_reqs(guard, prompt, 1)[0],
                }
                for label, req in reqs.items():
                    cache = RadixCache.create_simulated(
                        page_size=16,
                        enable_kv_cache_events=True,
                        dynamo_kv_event_format=dynamo_format,
                    )
                    cache.take_events()
                    key = RadixKey.from_req(req, req.origin_input_ids)
                    cache.insert(InsertParams(key=key, value=None))
                    events = [
                        e for e in cache.take_events() if isinstance(e, BlockStored)
                    ]
                    self.assertTrue(events)
                    self.assertTrue(all(e.cache_salt == req.cache_salt for e in events))
                    stored[label] = {h for e in events for h in e.block_hashes}
                self.assertFalse(stored["first"] & stored["text"])
                self.assertFalse(stored["first"] & stored["second"])
                self.assertFalse(stored["second"] & stored["text"])


if __name__ == "__main__":
    unittest.main()
