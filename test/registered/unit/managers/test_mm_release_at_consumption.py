"""Image feature lifetime across checkpoints, retraction and admission."""

import sys
import weakref
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_decode
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_mm,
    get_parallel,
    get_schedule,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.scheduler_test_utils import empty_request_lists, release_only_retirer

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _image(*offsets, key=1):
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=list(offsets),
        feature=torch.ones(sum(end - start + 1 for start, end in offsets), 2),
        identity=bytes([key]) * 32,
        hash=key,
        pad_value=key,
    )


@pytest.fixture(autouse=True)
def _release_enabled():
    with (
        get_context().override_server_args(),
        envs.SGLANG_ENABLE_MM_RELEASE_AT_CONSUMPTION.override(True),
    ):
        yield


class _Cache(UnifiedRadixCacheFixtures):
    def __init__(self, *, page_size=1, capacity=512, components=(ComponentType.FULL,)):
        self.cfg = CacheConfig(
            components=components,
            kv_size=capacity,
            max_context_len=capacity,
            page_size=page_size,
            num_layers=4,
            full_attention_layer_ids=(0, 2),
            enable_mamba_extra_buffer=ComponentType.MAMBA in components,
            sliding_window_size=32 if ComponentType.SWA in components else None,
        )
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            self.tree, self.allocator, self.pool = build_fixture(
                self.cfg, tree_core_backend="python"
            )
        # build_fixture publishes its own dummy server config.
        get_context().override("test_mm_release", mm_feature_transport="cpu")

    def inflight(self, *images, length=128, token=1):
        req, _ = self._make_inflight_req(
            self.tree, self.allocator, self.pool, [token] * length, allocated=True
        )
        req.rid = str(req.rid)
        req.sampling_params.max_new_tokens = 16
        req.output_ids.append(42)
        req.multimodal_inputs = MultimodalInputs(mm_items=list(images))
        return req

    def retract(self, req):
        assert release_only_retirer(tree_cache=self.tree).retract(
            req, evict_for_req_count=0, offload_kv=True
        )


def test_release_at_page_boundary():
    cache = _Cache(page_size=16)
    first, second, tail = _image((2, 5)), _image((8, 15)), _image((16, 18))
    pixels = weakref.ref(first.feature)
    second.feature = list(second.feature.chunk(2))
    req = cache.inflight(first, second, tail)
    req.extend_end = 19
    checkpoint_kv_cache(req, cache.tree)
    assert req.kv.cache_inserted_len == 16
    assert first.feature is second.feature is None
    assert pixels() is None
    assert tail.feature is not None
    assert req.mm_required_prefix_len == 16
    req.extend_end = 128
    checkpoint_kv_cache(req, cache.tree)
    assert tail.feature is None
    assert req.mm_required_prefix_len == 19


def test_retain_images_when_prefix_reuse_is_unsafe():
    cache = _Cache()
    for disabled in (
        envs.SGLANG_ENABLE_MM_RELEASE_AT_CONSUMPTION.override(False),
        envs.SGLANG_RADIX_FORCE_MISS.override(True),
        get_memory().override(disable_radix_cache=True),
        get_disagg().override(disaggregation_mode="decode"),
        get_parallel().override(pp_size=2),
        get_lora().override(enable_lora_overlap_loading=True),
        get_schedule().override(enable_priority_scheduling=True),
        get_mm().override(mm_feature_transport="cuda_ipc"),
        get_mm().override(mm_feature_transport="cuda_vmm"),
        get_exec().features.override(enable_encoder_swa_bounded_replay=True),
        patch.object(cache.tree, "window_reprefill_tail_tokens", return_value=32),
    ):
        with disabled:
            image = _image((2, 5))
            req = cache.inflight(image, length=32)
            checkpoint_kv_cache(req, cache.tree)
            assert image.feature is not None
        cache.retract(req)
        assert req.mm_prefix_hold is None


@pytest.mark.parametrize(
    "component, option",
    [
        (ComponentType.SWA, envs.SGLANG_OPT_RELEASE_PREFILL_SWA),
        (ComponentType.MAMBA, envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK),
    ],
)
def test_early_auxiliary_unlock_keeps_pixels(component, option):
    cache = _Cache(page_size=16, components=(ComponentType.FULL, component))
    image = _image((2, 5))
    req = cache.inflight(image)
    if cache.cfg.has_mamba:
        req.kv.mamba_last_track_seqlen = 64
    with option.override(True):
        checkpoint_kv_cache(req, cache.tree)
    assert req.kv.cache_inserted_len >= 6
    assert image.feature is not None


@pytest.mark.parametrize(
    "fields",
    [
        dict(image_offsets=[12], image_pad_len=[4]),
        dict(has_causal_image_positions=False),
    ],
)
def test_non_chunked_encoders_keep_images(fields):
    cache = _Cache(page_size=16)
    image = _image((12, 15))
    req = cache.inflight(image, length=32)
    req.multimodal_inputs = MultimodalInputs(mm_items=[image], **fields)
    req.extend_end = 16
    checkpoint_kv_cache(req, cache.tree)
    assert image.feature is not None


def test_optimistic_prefill_keeps_images_for_a_yielded_attempt():
    cache = _Cache()
    image = _image((2, 5))
    req = cache.inflight(image)
    req.pending_bootstrap = True
    with get_disagg().override(disaggregation_mode="prefill"):
        checkpoint_kv_cache(req, cache.tree)
    assert image.feature is not None
    assert req.mm_required_prefix_len == 0


@pytest.mark.parametrize("streaming", [False, True])
def test_session_keeps_borrowed_media(streaming):
    cache = _Cache()
    image = _image((2, 5))
    req = cache.inflight(image)
    req.session = Session(capacity_of_str_len=1024, streaming=streaming)
    checkpoint_kv_cache(req, cache.tree)
    assert image.feature is not None
    assert req.mm_required_prefix_len == 0


@pytest.mark.parametrize("start", [0, 90])
def test_logprob_lookup_cannot_reuse_a_partial_page(start):
    cache = _Cache(page_size=64)
    image = _image((64, 80))
    req = cache.inflight(image)
    req.return_logprob = True
    req.logprob_start_len = start
    checkpoint_kv_cache(req, cache.tree)
    cache.retract(req)
    req.init_next_round_input(cache.tree)
    assert req.prefix_len == start // 64 * 64
    assert image.feature is not None


def test_combined_encoder_keeps_all_images_until_last_run():
    cache = _Cache()
    images = [_image((1, 2), (4, 5)), _image((8, 9), (11, 12), key=2)]
    req = cache.inflight(*images, length=16)
    with (
        patch.object(mm_schedule, "embedding_cache", MultiModalStaticCache(0)),
    ):
        req.extend_end = 8
        checkpoint_kv_cache(req, cache.tree)
        # With no embedding cache, the second chunk re-encodes both images.
        out, _ = mm_schedule._get_chunked_prefill_embedding(
            lambda items: torch.cat([i.feature for i in items]),
            images,
            [0, 2],
            [8],
            [8],
            [images[0].offsets + images[1].offsets],
            torch.zeros(8, dtype=torch.long),
        )
        assert out.shape == (4, 2)
        req.extend_end = 16
        checkpoint_kv_cache(req, cache.tree)
    assert all(i.feature is None for i in images)
    assert req.mm_required_prefix_len == 13


@pytest.mark.parametrize(
    "extra",
    [
        (),
        (ComponentType.MAMBA,),
        (ComponentType.SWA,),
        (ComponentType.SWA, ComponentType.MAMBA),
    ],
)
def test_retraction_preserves_only_checkpointed_images(extra):
    cache = _Cache(page_size=16, components=(ComponentType.FULL, *extra))
    first, second = _image((4, 32)), _image((70, 79))
    req = cache.inflight(first, second)
    if cache.cfg.has_mamba:
        req.kv.mamba_last_track_seqlen = 64
    checkpoint_kv_cache(req, cache.tree)
    assert first.feature is None
    assert (second.feature is not None) == cache.cfg.has_mamba
    cache.retract(req)
    cache.tree.evict(EvictParams(num_tokens=512))
    req.init_next_round_input(cache.tree, defer_cow_slot=True)
    assert req.prefix_len == (64 if cache.cfg.has_mamba else 128)
    assert req.prefix_len >= req.mm_required_prefix_len
    req.release_mm_prefix_hold(cache.tree)
    cache.tree.evict(EvictParams(num_tokens=512))
    cache.tree.sanity_check()
    req.init_next_round_input(cache.tree, defer_cow_slot=True)
    assert req.prefix_len == 0


@pytest.mark.parametrize("loaded", [0, 64])
def test_admission_checks_delivered_host_prefix(loaded):
    cache = _Cache()
    req = cache.inflight(_image((8, 32)))
    checkpoint_kv_cache(req, cache.tree)
    cache.retract(req)
    req.release_mm_prefix_hold(cache.tree)
    cache.tree.evict(EvictParams(num_tokens=512))
    req.init_next_round_input(cache.tree)
    req.host_hit_length = 64
    adder = PrefillAdder(
        1, cache.tree, cache.allocator, ScheduleBatch(reqs=[]), 1.0, 512, 512
    )
    with patch.object(
        cache.tree, "init_load_back", return_value=(loaded, req.last_node)
    ) as load:
        result = adder.add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )
    load.assert_called_once()
    if loaded:
        assert adder.can_run_list == [req]
        assert req.prefix_len == loaded
    else:
        assert result == AddReqResult.MM_PREFIX_MISS
        assert not adder.can_run_list
        assert req.lock is None


class _AdmissionHarness:
    """Run scheduler admission on the fixture's real request lists and radix tree."""

    _get_new_batch_prefill_raw = Scheduler._get_new_batch_prefill_raw
    _ack_waiting_health_checks = Scheduler._ack_waiting_health_checks
    _maybe_log_schedule_decision = Scheduler._maybe_log_schedule_decision
    _drop_unadmitted_match = Scheduler._drop_unadmitted_match
    _abort_waiting = Scheduler._abort_waiting
    _abort_chunked = Scheduler._abort_chunked
    _abort_unavailable = Scheduler._abort_unavailable
    _wait_sends_drained = Scheduler._wait_sends_drained
    release_prefill_sender = Scheduler.release_prefill_sender
    get_prefill_adder_class = Scheduler.get_prefill_adder_class
    get_max_running_requests = Scheduler.get_max_running_requests
    can_schedule_lora_req = Scheduler.can_schedule_lora_req
    chunked_req = Scheduler.chunked_req
    disaggregation_mode = Scheduler.disaggregation_mode
    flush_cache = Scheduler.flush_cache


def _scheduler(cache, waiting):
    s = _AdmissionHarness()
    empty_request_lists(s)
    move(waiting, s.waiting_queue)
    s.tree_cache = cache.tree
    s.req_to_token_pool = cache.pool
    s.token_to_kv_pool_allocator = cache.allocator
    s.request_retirer = release_only_retirer(
        tree_cache=cache.tree, beam_coordinator=Mock()
    )
    s.request_retirer.send_abort_output = Mock()
    s.schedule_planner = SchedulePlanner("fcfs", cache.tree, False, False, False)
    s.grammar_manager = Mock()
    s.grammar_manager.has_waiting_grammars.return_value = False
    s.invariant_checker = Mock()
    s.get_num_allocatable_reqs = Mock(return_value=4)
    s.new_token_ratio_tracker = SimpleNamespace(current=0.05)
    s.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(attn_backend=None))
    s.enable_lora = s.is_mixed_chunk = s.is_hybrid_swa = False
    s.enable_priority_preemption = s.log_schedule_decisions = False
    s.enable_hicache_storage = s.enable_lmcache = False
    s.enable_unified_cache_external_linker = False
    s.page_size = 1
    s.processed_tokens_counter = s.priority_scheduling_preemption_threshold = 0
    s.max_prefill_bs = s.max_running_requests = 4
    s.max_prefill_tokens = s.chunked_prefill_size = 8192
    s.min_free_slots_delayer = s.dynamic_chunk_sizer = s.truncation_align_size = None
    s.model_config = s.spec_algorithm = None
    return s


def _admit(scheduler):
    # Exercise the real waiting queue and PrefillAdder up to batch construction.
    class Built(Exception):
        pass

    def capture(reqs, *args, **kwargs):
        raise Built(list(reqs))

    with patch.object(ScheduleBatch, "init_new", side_effect=capture):
        try:
            scheduler._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))
        except Built as built:
            return built.args[0]
    return []


@pytest.mark.parametrize("component", [ComponentType.SWA, ComponentType.MAMBA])
def test_logprob_cap_can_lose_an_earlier_checkpoint(component):
    cache = _Cache(page_size=16, components=(ComponentType.FULL, component))
    image = _image((4, 32))
    req = cache.inflight(image)
    req.return_logprob = True
    req.logprob_start_len = 64
    token = req.output_ids.pop()
    for end in (64, 128):
        if end == 128:
            req.output_ids.append(token)
        if cache.cfg.has_mamba:
            req.kv.mamba_last_track_seqlen = end
        req.extend_end = end
        checkpoint_kv_cache(req, cache.tree)
    cache.retract(req)
    # The final lock cannot protect the auxiliary state at the lookup cap.
    windows = cache.allocator.sub_pool_roles()[1]
    cache.tree.evict(
        EvictParams(
            mamba_num=int(cache.cfg.has_mamba),
            window_num_tokens={name: 64 for name in windows},
        )
    )
    scheduler = _scheduler(cache, [req])
    scheduler.page_size = 16
    assert _admit(scheduler) == [req]
    assert image.feature is not None


@pytest.mark.parametrize("mode", ["null", "prefill"])
def test_lost_prefix_aborts_once_and_admits_next_request(mode):
    cache = _Cache()
    pending = _image((70, 79))
    req = cache.inflight(_image((4, 32)), pending)
    req.extend_end = 64
    checkpoint_kv_cache(req, cache.tree)
    cache.retract(req)
    text = Req("text", "", array("q", [2] * 8), SamplingParams(max_new_tokens=8))
    s = _scheduler(cache, [req, text])
    s.metrics_reporter = Mock()
    s.gc_controller = Mock()
    s.draft_worker = None
    assert s.flush_cache(empty_cache=False, pp_all_idle=True)
    assert req.mm_prefix_hold is None
    if mode == "prefill":
        req.disagg_kv_sender = Mock()
        req.metadata_buffer_index = 3
        s.req_to_metadata_buffer_idx_allocator = Mock()
    with get_disagg().override(disaggregation_mode=mode):
        assert _admit(s) == [text]
    assert not s.waiting_queue
    assert req.owner_list is None and pending.feature is None
    s.request_retirer.beam_coordinator.retire_group.assert_called_once_with(req)
    sent = s.request_retirer.send_abort_output
    sent.assert_called_once()
    assert (
        sent.call_args.args[0].finished_reason["status_code"]
        == HTTPStatus.SERVICE_UNAVAILABLE
    )
    if mode == "prefill":
        req.disagg_kv_sender.abort.assert_called_once()
        req.disagg_kv_sender.clear.assert_called_once()
        s.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)


def test_failed_lock_owner_is_not_retried_while_awaiting_abort():
    cache = _Cache(capacity=8000)
    req = cache.inflight(_image((4, 32)), length=6000)
    checkpoint_kv_cache(req, cache.tree)
    cache.retract(req)
    text = Req("text", "", array("q", [2] * 3000), SamplingParams(max_new_tokens=16))
    s = _scheduler(cache, [req, text])
    # Force a miss even though the released image still owns a tree lock.
    with envs.SGLANG_RADIX_FORCE_MISS.override(True):
        assert not _admit(s)
    s.request_retirer.send_abort_output.assert_called_once()
    assert list(s.waiting_queue) == [text]
    assert req.mm_prefix_hold is None
    assert _admit(s) == [text]


def test_abort_releases_the_waiting_lock_once():
    cache = _Cache()
    req = cache.inflight(_image((4, 32)))
    checkpoint_kv_cache(req, cache.tree)
    cache.retract(req)
    hold = req.mm_prefix_hold
    assert hold is not None
    s = _scheduler(cache, [req])
    with patch.object(cache.tree, "unlock", wraps=cache.tree.unlock) as unlock:
        s.request_retirer.abort(req)
        unlock.assert_called_once_with(hold)
    assert not s.waiting_queue
    assert req.mm_prefix_hold is None
    assert cache.tree.evictable_size() == 128
    cache.tree.sanity_check()


@pytest.mark.parametrize(
    "policy, length", [("fcfs", 1000), ("fcfs", 3000), ("lpm", 3000), ("lora", 3000)]
)
def test_only_a_blocked_queue_needs_to_retry_the_lock_owner(policy, length):
    cache = _Cache(capacity=8000)
    req = cache.inflight(_image((4, 32)), length=6000)
    checkpoint_kv_cache(req, cache.tree)
    cache.retract(req)
    text = Req("text", "", array("q", [2] * length), SamplingParams(max_new_tokens=16))
    s = _scheduler(cache, [text, req])
    if policy == "lora":
        text.lora_id = "a"
        s.enable_lora = True
        s.lora_drainer = None
        s.enable_lora_overlap_loading = False

        class OneSlot:
            max_loras_per_batch = 1
            num_pinned_loras = 0
            validate_lora_batch = LoRAManager.validate_lora_batch

        s.tp_worker.model_runner.lora_manager = OneSlot()
    if policy == "lpm":
        s.schedule_planner = SchedulePlanner("lpm", cache.tree, False, False, False)
        # An already formed LPM batch excludes the lock owner.
        s.schedule_planner._bounded.active = True
        s.schedule_planner._bounded.members = [text]
    if length == 1000:
        assert _admit(s) == [text, req]
        assert not s.waiting_queue
    else:
        assert _admit(s) == [req]
        assert list(s.waiting_queue) == [text]
    assert req.mm_prefix_hold is None and req.lock is not None


@pytest.mark.parametrize(
    "max_new_tokens, ignore_eos, extra_slots, release",
    [
        (128, False, 0, True),
        (129, False, 0, False),
        (129, False, 1, False),
        (129, True, 0, True),
    ],
)
def test_overcommitted_decode_keeps_new_images_recomputable(
    max_new_tokens, ignore_eos, extra_slots, release
):
    cache = _Cache(capacity=512)
    # Role-switching prefill can inherit a decode pool with extra free rows.
    cache.pool.size -= extra_slots
    cache.pool.pre_alloc_size = extra_slots
    other = cache.inflight(length=64, token=3)
    checkpoint_kv_cache(other, cache.tree)
    image = _image((4, 32))
    req = cache.inflight(image, length=128)
    req.sampling_params.max_new_tokens = max_new_tokens
    req.sampling_params.ignore_eos = ignore_eos
    checkpoint_kv_cache(req, cache.tree)
    assert (image.feature is None) == release
    cache.retract(req)
    assert (req.mm_prefix_hold is not None) == release


@pytest.mark.parametrize("unschedulable", [False, True])
def test_idle_owners_blocked_by_each_other_release_one_hold(unschedulable):
    cache = _Cache(capacity=8192)
    reqs = []
    for i in (1, 2):
        req = cache.inflight(_image((4, 32)), length=1000, token=i)
        reqs.append(req)
        req.multimodal_inputs.mrope_positions = torch.arange(1000).repeat(3, 1)
        req.sampling_params.max_new_tokens = 7000
        checkpoint_kv_cache(req, cache.tree)
        req.output_ids.extend([42] * 2499)
        cache.retract(req)
        assert req.mm_prefix_hold is not None
    s = _scheduler(cache, reqs)
    with patch.object(cache.tree, "transfers_in_flight", return_value=True):
        assert not _admit(s)
        assert cache.tree.evictable_size() == 0
    # A shared budget can report UNSCHEDULABLE when no running row will
    # return memory, because the waiting locks hold no rows.
    with patch.object(PrefillBudget, "unschedulable", unschedulable):
        assert not _admit(s)
    assert cache.tree.evictable_size() == 1000
    assert _admit(s) == [reqs[0]]
    assert reqs[0].multimodal_inputs.mrope_positions.shape == (3, reqs[0].seqlen)
    s.request_retirer.send_abort_output.assert_not_called()


@pytest.mark.parametrize("already_waiting", [False, True])
def test_parked_image_does_not_abort_the_last_decoder(already_waiting):
    cache = _Cache(capacity=512)
    image = cache.inflight(_image((4, 32)), length=256, token=2)
    checkpoint_kv_cache(image, cache.tree)
    assert image.mm_required_prefix_len == 33
    text = cache.inflight(length=256, token=1)
    text.multimodal_inputs = None
    text.output_ids.append(42)
    checkpoint_kv_cache(text, cache.tree)
    if already_waiting:
        cache.retract(image)
    batch = ScheduleBatch(
        reqs=[text] if already_waiting else [text, image],
        token_to_kv_pool_allocator=cache.allocator,
        tree_cache=cache.tree,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    assert not batch.check_decode_mem()
    with patch.object(batch, "filter_batch") as keep:
        requeued, _, aborted = retract_decode(
            batch=batch,
            request_retirer=release_only_retirer(tree_cache=cache.tree),
            waiting_queue=[image] if already_waiting else [],
        )
    assert not aborted
    assert requeued == ([] if already_waiting else [image])
    assert image.mm_prefix_hold is None
    keep.assert_called_once_with(keep_indices=[0])
    assert batch.check_decode_mem(selected_indices=[0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
