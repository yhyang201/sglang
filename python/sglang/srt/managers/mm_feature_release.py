"""Release image features only when a protected KV prefix can replace them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_mm,
    get_parallel,
    get_schedule,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


def release_inserted_mm_features(req: Req, tree_cache: BasePrefixCache) -> None:
    """Drop images only when re-prefill can reuse their full checkpoint."""
    inserted_len = min(req.kv.cache_inserted_len, req.kv.cache_protected_len)
    if inserted_len <= req.mm_required_prefix_len or req.lock is None:
        return

    # A later turn can borrow the same image but use a different cache key.
    if req.session is not None or req.session_id is not None:
        return
    if (
        # Legacy LLaVA can re-read every image on a later chunk.
        req.multimodal_inputs.image_offsets is not None
        or not req.multimodal_inputs.has_causal_image_positions
        or req.input_embeds is not None
        or req.positional_embed_overrides is not None
        or req.bidir_prefix_len >= 0
        or req.is_dllm()
        or get_memory().disable_radix_cache
        or get_parallel().pp_size != 1
        or get_disagg().disaggregation_mode == "decode"
        # Optimistic prefill may yield its KV and restart without a lock.
        or req.pending_bootstrap
        # Pinning a low-priority victim can block its preemptor.
        or get_schedule().enable_priority_scheduling
        # A blocked queue head can evict the async adapter a hold owner needs.
        or get_lora().enable_lora_overlap_loading
        # Deferred IPC/VMM reconstruction can leave a proxy on some TP ranks.
        or get_mm().mm_feature_transport != "cpu"
    ):
        return

    items = req.multimodal_inputs.mm_items
    if not items:
        return
    # For a single item, skip the limits below until the image is covered.
    # Otherwise reject unsafe requests before walking a large image list.
    single = len(items) == 1
    if not single and not _can_reuse_mm_checkpoint(req=req, tree_cache=tree_cache):
        return

    images = []
    grouped = False
    for item in items:
        if not item.is_image():
            continue
        if not item.offsets:
            return
        if len(item.offsets) != 1:
            grouped = True
        images.append(item)
    # mm_schedule encodes all images together if any image spans several
    # runs. A cache miss on a later run will need the earlier images too.
    group_end = None
    if grouped:
        group_end = max(end for item in images for _, end in item.offsets) + 1
        if group_end > inserted_len:
            return

    for item in images:
        end = group_end if group_end is not None else item.offsets[0][1] + 1
        if (
            end <= inserted_len
            and item.precomputed_embeddings is None
            and _is_releasable_feature(item.feature)
        ):
            if single and not _can_reuse_mm_checkpoint(req=req, tree_cache=tree_cache):
                return
            item.feature = None
            req.mm_required_prefix_len = max(req.mm_required_prefix_len, end)


def _is_releasable_feature(feature) -> bool:
    if isinstance(feature, torch.Tensor):
        return True
    return (
        isinstance(feature, (list, tuple))
        and bool(feature)
        and all(isinstance(tensor, torch.Tensor) for tensor in feature)
    )


def _can_reuse_mm_checkpoint(req: Req, tree_cache: BasePrefixCache) -> bool:
    # Variable-length decodes can be overcommitted by the early-EOS
    # discount. Above an equal share of KV, keep new images recomputable
    # so a retraction can reclaim their prompt. Fixed lengths skip the discount.
    if not req.mm_required_prefix_len and not req.sampling_params.ignore_eos:
        rows = tree_cache.req_to_token_pool
        active = rows.size + rows.pre_alloc_size - rows.available_size()
        length = len(req.origin_input_ids) + req.sampling_params.max_new_tokens
        if active * length > tree_cache.token_to_kv_pool_allocator.size_full:
            return False
    # These modes replay earlier tokens or evict auxiliary state even while
    # the full-attention prefix is still locked.
    if (
        envs.SGLANG_RADIX_FORCE_MISS.get()
        or get_exec().features.enable_encoder_swa_bounded_replay
        or tree_cache.window_reprefill_tail_tokens(req)
        # A later chunk moves the lock past the logprob lookup limit.
        # Auxiliary state at the earlier checkpoint can then be evicted.
        or (
            req.return_logprob
            and req.logprob_start_len >= 0
            and (tree_cache.supports_swa() or tree_cache.supports_mamba())
        )
        or (tree_cache.supports_swa() and envs.SGLANG_OPT_RELEASE_PREFILL_SWA.get())
        or (
            tree_cache.supports_mamba() and envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
        )
    ):
        return False
    # A shorter lookup (e.g. for input logprobs) can also lose a partial
    # page, a bigram boundary or a Mamba snapshot.
    return req._compute_max_prefix_len(req.seqlen) >= req.extend_end
