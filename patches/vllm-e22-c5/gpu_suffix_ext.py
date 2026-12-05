"""GPU-Side Zero-Lag Suffix/N-gram Draft Extender for DeepSeek-V4.1-Flash (vLLM v1).

Solves AsyncScheduler suffix-matching offset drift by splitting responsibilities cleanly:
  1. Scheduler (CPU) uses a fast O(new_tokens) 4-gram suffix probe ONLY as a width hint
     to pick an exact already-captured CUDA graph size (C1 k_ext in {0, 4, 6, 9, 12} ->
     M in {6, 10, 12, 15, 18}), sending [-1] * k_ext placeholders. When no suffix copy
     is active, stock Block-2 (M=6 / M=10) runs untouched -> zero regression on prose /
     novel code.
  2. Worker (GPU, inside speculator.propose right after post_update) runs a 1024-wide
     vectorized Triton kernel directly on req_states.all_token_ids.gpu[req_idx, :total_len]
     plus the exact k_base DSpark Block-1 drafts (ZERO async lag, ZERO D2H sync, ~5-25 us):
       - Wide suffix steps (k_ext > 4): skips 3-layer Block-2 draft forward (-2.5..3ms),
         fills wide_draft[r, k_base : k_base + k_copy] directly from GPU token history,
         and exports exact cap = k_base + k_copy to dspark_adaptive.set_block2_cap so
         any unfilled slots reuse anchor experts (weight 0) in target MoE.
       - Stock Block-2 steps (k_ext == 4): runs Block-2 as usual, then upgrades
         wide_draft[r, k_base : k_base + k_copy] verbatim if GPU finds an exact suffix
         match (leaving Block-2 drafts untouched on miss).

Env vars (all default off):
  DSV41_GPU_SUFFIX_EXT=1          Enable GPU zero-lag suffix extender (default 0).
  DSV41_GPU_SUFFIX_MIN_MATCH=4    Minimum suffix match length (4..12, default 4).
  DSV41_GPU_SUFFIX_MAX_EXTRA=12   Max extra tokens past k_base (default 12 -> k_wide=17, M=18).
  DSV41_GPU_SUFFIX_FACTOR=2.5     Max continuation tokens = int(factor * match_len).
  DSV41_GPU_SUFFIX_MAX_HIST=16384 Max backward scan window on GPU (default 16384 tokens).
  DSV41_GPU_SUFFIX_SKIP_B2=1      Skip 3-layer Block-2 on wide (k_ext > 4) suffix steps (default 1).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import os

ENV_FLAG = "DSV41_GPU_SUFFIX_EXT"
ENV_MIN_MATCH = "DSV41_GPU_SUFFIX_MIN_MATCH"
ENV_MAX_EXTRA = "DSV41_GPU_SUFFIX_MAX_EXTRA"
ENV_FACTOR = "DSV41_GPU_SUFFIX_FACTOR"
ENV_MAX_HIST = "DSV41_GPU_SUFFIX_MAX_HIST"
ENV_SKIP_B2 = "DSV41_GPU_SUFFIX_SKIP_B2"

LOG_ENGAGED_SCHED = "dsv41: gpu suffix ext scheduler armed"
LOG_ENGAGED_WORKER = "dsv41: gpu suffix ext worker armed"

_TRITON_KERNEL = None
# Exact C1 extra widths matching run.sh default captured graphs [1,5,6,10,12,15,18,20,24]
# (M = 1 + 5 + k_ext -> 10, 12, 15, 18)
_C1_WIDTH_BUCKETS = (4, 6, 9, 12)
# Exact C2 extra widths matching [20, 24] -> M_per_req = 10 or 12 -> k_ext in {4, 6}
_C2_WIDTH_BUCKETS = (4, 6)


@dataclass(frozen=True)
class GpuSuffixConfig:
    enabled: bool = False
    min_match: int = 4
    max_extra: int = 12
    factor: float = 2.5
    max_hist: int = 16384
    skip_b2_on_wide: bool = True


def config_from_env(env=None) -> GpuSuffixConfig:
    env = os.environ if env is None else env
    on = (env.get(ENV_FLAG, "0") or "0").strip() == "1"
    min_match = max(4, min(12, int((env.get(ENV_MIN_MATCH, "4") or "4").strip())))
    max_extra = max(0, min(16, int((env.get(ENV_MAX_EXTRA, "12") or "12").strip())))
    factor = max(0.5, float((env.get(ENV_FACTOR, "2.5") or "2.5").strip()))
    max_hist = max(1024, int((env.get(ENV_MAX_HIST, "16384") or "16384").strip()))
    skip_b2 = (env.get(ENV_SKIP_B2, "1") or "1").strip() == "1"
    if on and max_extra <= 0:
        on = False
    return GpuSuffixConfig(
        enabled=on,
        min_match=min_match,
        max_extra=max_extra,
        factor=factor,
        max_hist=max_hist,
        skip_b2_on_wide=skip_b2,
    )


# ---------------------------------------------------------------------------
# Lightweight CPU 4-gram width hint tracker (ONLY chooses verify width!)
# ---------------------------------------------------------------------------
class _ReqHintState:
    __slots__ = ("tokens", "prompt_len", "index", "cooldown", "last_was_wide", "last_k_ext", "miss_streak")

    def __init__(self, prompt_tokens: list[int]):
        self.tokens: list[int] = list(prompt_tokens)
        self.prompt_len: int = len(prompt_tokens)
        # Maps 4-gram -> (prev_pos, latest_pos) so O(1) lookup always finds the prior occurrence!
        self.index: dict[tuple[int, int, int, int], tuple[int, int]] = {}
        self.cooldown: int = 0
        self.last_was_wide: bool = False
        self.last_k_ext: int = 0
        self.miss_streak: int = 0
        self._index_range(0, len(self.tokens))

    def _index_range(self, start: int, end: int) -> None:
        # Index ONLY prompt positions (< prompt_len) so lookup always returns the latest
        # occurrence inside the prompt (never shadowed by generated self-repetitions).
        toks = self.tokens
        idx = self.index
        lo = max(3, start)
        hi = min(end, self.prompt_len)
        for pos in range(lo, hi):
            key = (toks[pos - 3], toks[pos - 2], toks[pos - 1], toks[pos])
            cur = idx.get(key)
            if cur is None:
                idx[key] = (-1, pos)
            else:
                idx[key] = (cur[1], pos)

    def sync_to(self, all_toks: list[int]) -> int:
        old_n = len(self.tokens)
        new_n = len(all_toks)
        if new_n > old_n:
            self.tokens.extend(all_toks[old_n:new_n])
            self._index_range(old_n, new_n)
            return new_n - old_n
        return 0

    def probe_hint_width(self, cfg: GpuSuffixConfig, batch_size: int) -> int:
        """Return desired k_ext (>4 only when active context copying is detected), else 0."""
        if batch_size > 2 or self.cooldown > 0 or self.prompt_len < 256:
            if self.cooldown > 0:
                self.cooldown -= 1
            return 0
        toks = self.tokens
        n = len(toks)
        if n < self.prompt_len + 4:
            return 0

        idx = self.index
        best_ext = 0
        # Prompt-anchored wide escalation: ONLY trigger M=12..18 when copying verbatim
        # from a substantial prompt (prompt_len >= 256, prev_pos < prompt_len).
        # Short prompts (matched_short, bench_decode code/prose/structured) stay 100%
        # untouched on stock Block-2 + Dual-Rail RoCE Direct AR -> ZERO regression!
        prompt_min_wide = max(5, cfg.min_match + 1)
        scan_lo = max(self.prompt_len, n - 8)
        for end_pos in range(n - 1, scan_lo - 1, -1):
            key = (toks[end_pos - 3], toks[end_pos - 2], toks[end_pos - 1], toks[end_pos])
            pair = idx.get(key)
            if pair is None:
                continue
            prev_pos = pair[0] if pair[1] >= end_pos else pair[1]
            # Strictly require the matched source to live inside the prompt!
            if prev_pos < 0 or prev_pos >= self.prompt_len:
                continue
            avail = self.prompt_len - (prev_pos + 1)
            if avail < 6:
                continue
            mlen = 4
            while mlen < 12 and prev_pos - mlen >= 0 and end_pos - mlen >= 0:
                if toks[prev_pos - mlen] == toks[end_pos - mlen]:
                    mlen += 1
                else:
                    break
            if mlen >= prompt_min_wide:
                prop = min(cfg.max_extra, avail, int(cfg.factor * mlen))
                if prop > best_ext:
                    best_ext = prop
                if best_ext >= cfg.max_extra:
                    break

        if best_ext <= 4:
            return 0

        buckets = _C1_WIDTH_BUCKETS if batch_size == 1 else _C2_WIDTH_BUCKETS
        chosen = 0
        for b in buckets:
            if b <= cfg.max_extra and b >= best_ext:
                chosen = b
                break
        if chosen == 0:
            for b in reversed(buckets):
                if b <= cfg.max_extra:
                    chosen = b
                    break
        return chosen if chosen > 4 else 0


class _HintPool:
    def __init__(self, cfg: GpuSuffixConfig):
        self.cfg = cfg
        self.states: dict[str, _ReqHintState] = {}

    def get_or_create(self, req) -> _ReqHintState:
        rid = req.request_id
        st = self.states.get(rid)
        if st is None:
            prompt = list(getattr(req, "prompt_token_ids", ()) or ())
            st = _ReqHintState(prompt)
            self.states[rid] = st
        return st

    def on_step_feedback(self, req_id: str, new_tokens: int, k_base: int) -> None:
        st = self.states.get(req_id)
        if st is None:
            return
        if st.last_was_wide:
            # new_tokens includes the 1 bonus/anchor token, so accepted drafts = new_tokens - 1
            accepted_drafts = max(0, new_tokens - 1)
            if accepted_drafts <= k_base:
                st.miss_streak += 1
                st.cooldown = min(2, st.miss_streak)
            else:
                st.miss_streak = 0
            st.last_was_wide = False

    def prune(self, active_ids: set[str]) -> None:
        dead = [rid for rid in self.states if rid not in active_ids]
        for rid in dead:
            del self.states[rid]


# ---------------------------------------------------------------------------
# GPU 1024-wide vectorized Triton Suffix Match & Extend Kernel (~5-25 us!)
# ---------------------------------------------------------------------------
def _get_triton_kernel():
    global _TRITON_KERNEL
    if _TRITON_KERNEL is not None:
        return _TRITON_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _gpu_suffix_extend_kernel(
        idx_mapping_ptr,
        all_token_ids_ptr,
        all_token_ids_stride,
        total_len_ptr,
        d1_ptr,
        d1_stride,
        req_k_ext_ptr,
        wide_draft_ptr,
        wide_draft_stride,
        out_cap_ptr,
        out_mlen_ptr,
        min_match,
        factor_num,
        factor_den,
        max_hist,
        overwrite_miss: tl.constexpr,
        k_base: tl.constexpr,
        k_wide: tl.constexpr,
        MAX_EXT: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        r = tl.program_id(0)
        k_req = tl.load(req_k_ext_ptr + r)
        if k_req <= 0:
            if overwrite_miss:
                tl.store(out_cap_ptr + r, 1000000)
            tl.store(out_mlen_ptr + r, 0)
            return

        req_idx = tl.load(idx_mapping_ptr + r)
        if req_idx < 0:
            if overwrite_miss:
                tl.store(out_cap_ptr + r, k_base)
            tl.store(out_mlen_ptr + r, 0)
            return

        L = tl.load(total_len_ptr + req_idx)
        row_base = all_token_ids_ptr + req_idx * all_token_ids_stride

        # Always preserve Block-1 drafts [0..k_base-1] in wide_draft when overwrite_miss=1
        if overwrite_miss:
            for j in tl.static_range(0, k_base):
                dj = tl.load(d1_ptr + r * d1_stride + j)
                tl.store(wide_draft_ptr + r * wide_draft_stride + j, dj)

        if L < 8:
            if overwrite_miss:
                for j in tl.static_range(0, MAX_EXT):
                    if k_base + j < k_wide:
                        tl.store(wide_draft_ptr + r * wide_draft_stride + k_base + j, 0)
                tl.store(out_cap_ptr + r, k_base)
            tl.store(out_mlen_ptr + r, 0)
            return

        # Load exact 12-token query pattern ending at d1[k_base-1]:
        #   q0 = d1[4], q1 = d1[3], q2 = d1[2], q3 = d1[1], q4 = d1[0],
        #   q5 = all_tokens[L-1], ..., q11 = all_tokens[L-7]
        # (for k_base=5; generalized via static indexing below)
        q0 = tl.load(d1_ptr + r * d1_stride + (k_base - 1))
        q1 = tl.load(d1_ptr + r * d1_stride + (k_base - 2))
        q2 = tl.load(d1_ptr + r * d1_stride + (k_base - 3))
        q3 = tl.load(d1_ptr + r * d1_stride + (k_base - 4))
        q4 = tl.load(d1_ptr + r * d1_stride + (k_base - 5)) if k_base >= 5 else tl.load(row_base + L - 1)
        off_h = 5 - k_base  # 0 when k_base == 5
        q5 = tl.load(row_base + L - 1 - off_h, mask=(L - 1 - off_h) >= 0, other=-1)
        q6 = tl.load(row_base + L - 2 - off_h, mask=(L - 2 - off_h) >= 0, other=-1)
        q7 = tl.load(row_base + L - 3 - off_h, mask=(L - 3 - off_h) >= 0, other=-1)
        q8 = tl.load(row_base + L - 4 - off_h, mask=(L - 4 - off_h) >= 0, other=-1)
        q9 = tl.load(row_base + L - 5 - off_h, mask=(L - 5 - off_h) >= 0, other=-1)
        q10 = tl.load(row_base + L - 6 - off_h, mask=(L - 6 - off_h) >= 0, other=-1)
        q11 = tl.load(row_base + L - 7 - off_h, mask=(L - 7 - off_h) >= 0, other=-1)

        # Search pos in [start_pos, L - 2] (must have at least 1 continuation token at pos+1)
        start_pos = tl.maximum(3, L - max_hist)
        end_pos = L - 1  # exclusive -> max pos is L - 2

        best_score = tl.full((), -1, dtype=tl.int64)
        offs = tl.arange(0, BLOCK_S)

        cur = start_pos
        while cur < end_pos:
            pos = cur + offs
            valid = (pos >= 3) & (pos < end_pos)
            t0 = tl.load(row_base + pos, mask=valid, other=-2)
            t1 = tl.load(row_base + pos - 1, mask=valid, other=-2)
            t2 = tl.load(row_base + pos - 2, mask=valid, other=-2)
            t3 = tl.load(row_base + pos - 3, mask=valid, other=-2)
            m4 = valid & (t0 == q0) & (t1 == q1) & (t2 == q2) & (t3 == q3)

            # Only load deeper positions if any lane in this chunk had a 4-gram hit!
            any_m4 = tl.sum(m4.to(tl.int32), axis=0) > 0
            if any_m4:
                m5 = m4 & (pos >= 4) & (tl.load(row_base + pos - 4, mask=m4 & (pos >= 4), other=-2) == q4)
                m6 = m5 & (pos >= 5) & (tl.load(row_base + pos - 5, mask=m5 & (pos >= 5), other=-2) == q5)
                m7 = m6 & (pos >= 6) & (tl.load(row_base + pos - 6, mask=m6 & (pos >= 6), other=-2) == q6)
                m8 = m7 & (pos >= 7) & (tl.load(row_base + pos - 7, mask=m7 & (pos >= 7), other=-2) == q7)
                m9 = m8 & (pos >= 8) & (tl.load(row_base + pos - 8, mask=m8 & (pos >= 8), other=-2) == q8)
                m10 = m9 & (pos >= 9) & (tl.load(row_base + pos - 9, mask=m9 & (pos >= 9), other=-2) == q9)
                m11 = m10 & (pos >= 10) & (tl.load(row_base + pos - 10, mask=m10 & (pos >= 10), other=-2) == q10)
                m12 = m11 & (pos >= 11) & (tl.load(row_base + pos - 11, mask=m11 & (pos >= 11), other=-2) == q11)
                mlen = (
                    4 * m4.to(tl.int32)
                    + m5.to(tl.int32)
                    + m6.to(tl.int32)
                    + m7.to(tl.int32)
                    + m8.to(tl.int32)
                    + m9.to(tl.int32)
                    + m10.to(tl.int32)
                    + m11.to(tl.int32)
                    + m12.to(tl.int32)
                )
                ok_m = mlen >= min_match
                score = tl.where(
                    ok_m,
                    (mlen.to(tl.int64) << 32) | pos.to(tl.int64),
                    tl.full([BLOCK_S], -1, dtype=tl.int64),
                )
                chunk_best = tl.max(score, axis=0)
                best_score = tl.maximum(best_score, chunk_best)
            cur += BLOCK_S

        best_mlen = tl.where(best_score >= 0, (best_score >> 32).to(tl.int32), 0)
        best_pos = tl.where(best_score >= 0, (best_score & 0xFFFFFFFF).to(tl.int32), 0)
        tl.store(out_mlen_ptr + r, best_mlen)

        if best_mlen >= min_match:
            avail = L - (best_pos + 1)
            prop = (best_mlen * factor_num) // factor_den
            k_copy = tl.minimum(k_req, tl.minimum(avail, prop))
            for j in tl.static_range(0, MAX_EXT):
                if k_base + j < k_wide:
                    if j < k_copy:
                        tok = tl.load(row_base + best_pos + 1 + j)
                        tl.store(wide_draft_ptr + r * wide_draft_stride + k_base + j, tok)
                    elif overwrite_miss:
                        tl.store(wide_draft_ptr + r * wide_draft_stride + k_base + j, 0)
            if overwrite_miss:
                tl.store(out_cap_ptr + r, k_base + k_copy)
        else:
            if overwrite_miss:
                for j in tl.static_range(0, MAX_EXT):
                    if k_base + j < k_wide:
                        tl.store(wide_draft_ptr + r * wide_draft_stride + k_base + j, 0)
                tl.store(out_cap_ptr + r, k_base)

    _TRITON_KERNEL = _gpu_suffix_extend_kernel
    return _TRITON_KERNEL


# ---------------------------------------------------------------------------
# Scheduler installation (width hint ONLY — never supplies draft token IDs!)
# ---------------------------------------------------------------------------
def install_scheduler(env=None, log=print) -> str:
    cfg = config_from_env(env)
    if not cfg.enabled:
        return "off"

    from vllm.v1.core.sched.scheduler import Scheduler
    try:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    except ImportError:
        AsyncScheduler = None

    if getattr(Scheduler, "_dsv41_gpu_suffix_sched", False):
        return "armed"

    def _get_pool(sched) -> _HintPool:
        pool = getattr(sched, "_dsv41_gpu_suffix_pool", None)
        if pool is None:
            pool = _HintPool(cfg)
            sched._dsv41_gpu_suffix_pool = pool
        return pool

    def _get_k_base(sched) -> int:
        kb = int(getattr(sched, "num_spec_tokens", 0) or 0)
        if kb > 0:
            return kb
        sc = getattr(sched, "speculative_config", None)
        return int(getattr(sc, "num_speculative_tokens", 0) or 0)

    def _apply_width_hints(sched, sched_output):
        k_base = _get_k_base(sched)
        if k_base <= 0:
            return
        sched_toks = getattr(sched_output, "num_scheduled_tokens", None)
        if not sched_toks:
            return
        pool = _get_pool(sched)
        reqs = getattr(sched, "requests", {}) or {}
        batch_size = len(sched_toks)
        max_wide_next = int(getattr(sched_output, "num_spec_tokens_to_schedule", k_base) or k_base)
        for rid in sched_toks:
            req = reqs.get(rid)
            if req is None or getattr(req, "is_prefill_chunk", False):
                continue
            if bool(getattr(req, "use_structured_output", False)):
                continue
            cur_spec = getattr(req, "spec_token_ids", None)
            if not cur_spec or len(cur_spec) < k_base:
                continue
            st = pool.get_or_create(req)
            all_toks = getattr(req, "all_token_ids", None)
            if all_toks is not None:
                st.sync_to(all_toks)
            k_ext = st.probe_hint_width(cfg, batch_size)
            if k_ext <= 4:
                continue
            max_toks = int(getattr(req, "max_tokens", 0) or 0)
            num_out = len(getattr(req, "output_token_ids", ()) or ())
            num_ph = int(getattr(req, "num_output_placeholders", 0) or 0)
            if max_toks > 0:
                rem = max_toks - num_out - num_ph - 1
                if rem < k_base + 5:
                    continue
                if k_base + k_ext > rem:
                    buckets = _C1_WIDTH_BUCKETS if batch_size == 1 else _C2_WIDTH_BUCKETS
                    fitted = 0
                    for b in reversed(buckets):
                        if b <= k_ext and k_base + b <= rem:
                            fitted = b
                            break
                    if fitted <= 4:
                        continue
                    k_ext = fitted
            req.spec_token_ids = list(cur_spec[:k_base]) + ([-1] * k_ext)
            if k_base + k_ext > max_wide_next:
                max_wide_next = k_base + k_ext
            st.last_was_wide = True
            st.last_k_ext = k_ext
        if max_wide_next > k_base:
            sched_output.num_spec_tokens_to_schedule = max_wide_next

    # Hook update_from_output to feed back exact accepted tokens to miss hysteresis
    orig_update_from_output = Scheduler.update_from_output

    @functools.wraps(orig_update_from_output)
    def wrapped_update_from_output(self, scheduler_output, model_runner_output):
        res = orig_update_from_output(self, scheduler_output, model_runner_output)
        pool = getattr(self, "_dsv41_gpu_suffix_pool", None)
        if pool is not None:
            k_base = _get_k_base(self)
            reqs = getattr(self, "requests", {}) or {}
            req_ids = getattr(model_runner_output, "req_ids", ()) or ()
            sampled = getattr(model_runner_output, "sampled_token_ids", ()) or ()
            for idx, rid in enumerate(req_ids):
                if idx < len(sampled) and sampled[idx] is not None:
                    pool.on_step_feedback(rid, len(sampled[idx]), k_base)
            pool.prune(set(reqs.keys()))
        return res

    Scheduler.update_from_output = wrapped_update_from_output

    # Hook AsyncScheduler._update_after_schedule (runs AFTER dspark_block2's hook!)
    if AsyncScheduler is not None and hasattr(AsyncScheduler, "_update_after_schedule"):
        orig_async = AsyncScheduler._update_after_schedule

        @functools.wraps(orig_async)
        def wrapped_async_after(self, scheduler_output, *args, **kwargs):
            out = orig_async(self, scheduler_output, *args, **kwargs)
            _apply_width_hints(self, scheduler_output)
            return out

        AsyncScheduler._update_after_schedule = wrapped_async_after

    Scheduler._dsv41_gpu_suffix_sched = True
    log(
        f"{LOG_ENGAGED_SCHED} (min_match={cfg.min_match}, max_extra={cfg.max_extra}, "
        f"factor={cfg.factor}, skip_b2={cfg.skip_b2_on_wide})",
        flush=True,
    )
    return "armed"


# ---------------------------------------------------------------------------
# Worker installation (GPU zero-lag Triton suffix extend inside propose)
# ---------------------------------------------------------------------------
def _widen_runner_buffers(runner, cfg: GpuSuffixConfig, log=print) -> int:
    import torch

    k_base = int(getattr(runner, "num_speculative_steps", 0) or 0)
    if k_base <= 0 or getattr(runner, "speculator", None) is None:
        return 0
    cur_dt = getattr(runner.req_states, "draft_tokens", None)
    cur_w = int(cur_dt.shape[1]) if (cur_dt is not None and cur_dt.dim() == 2) else k_base
    k_wide = max(cur_w, k_base + cfg.max_extra)
    runner._dsv41_gpu_suffix_k_wide = k_wide
    runner.speculator._dsv41_wide_k = max(int(getattr(runner.speculator, "_dsv41_wide_k", 0) or 0), k_wide)

    if cur_dt is not None and cur_dt.shape[1] < k_wide:
        new_dt = torch.zeros((cur_dt.shape[0], k_wide), dtype=cur_dt.dtype, device=cur_dt.device)
        new_dt[:, : cur_dt.shape[1]].copy_(cur_dt)
        runner.req_states.draft_tokens = new_dt

    rs = getattr(runner, "rejection_sampler", None)
    if rs is not None and hasattr(rs, "num_speculative_steps"):
        rs.num_speculative_steps = max(int(rs.num_speculative_steps), k_wide)
    smp = getattr(runner, "sampler", None)
    if smp is not None and hasattr(smp, "num_speculative_tokens"):
        smp.num_speculative_tokens = max(int(smp.num_speculative_tokens), 1 + k_wide)
    return k_wide


def install_worker(env=None, log=print) -> str:
    cfg = config_from_env(env)
    if not cfg.enabled:
        return "off"

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_dsv41_gpu_suffix_worker", False):
        return "armed"

    orig_load_model = GPUModelRunner.load_model
    orig_prepare = GPUModelRunner.prepare_inputs

    @functools.wraps(orig_prepare)
    def wrapped_prepare(self, *args, **kwargs):
        k_base = int(getattr(self, "num_speculative_steps", 0) or 0)
        scheduler_output = args[0] if args else kwargs.get("scheduler_output")
        sched_drafts = (
            getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
            if scheduler_output is not None
            else None
        )
        max_drafts = max((len(t) for t in sched_drafts.values()), default=0) if sched_drafts else 0
        if k_base > 0 and max_drafts > k_base and hasattr(self, "decode_query_len"):
            orig_dql = int(self.decode_query_len)
            self.decode_query_len = max(orig_dql, 1 + max_drafts)
            try:
                input_batch = orig_prepare(self, *args, **kwargs)
            finally:
                self.decode_query_len = orig_dql
        else:
            input_batch = orig_prepare(self, *args, **kwargs)

        spec = getattr(self, "speculator", None)
        if spec is not None and k_base > 0 and input_batch is not None:
            num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
            has_prefill = bool(getattr(input_batch, "has_prefill", False))
            has_struct = bool(getattr(scheduler_output, "has_structured_output_requests", False))
            next_k = int(getattr(scheduler_output, "num_spec_tokens_to_schedule", k_base) or k_base)
            next_ext = 0 if (has_prefill or has_struct or num_reqs <= 0) else max(0, min(cfg.max_extra, next_k - k_base))
            per_req_ext = (next_ext,) * num_reqs
            spec._dsv41_gpu_suffix_pending = (
                next_ext,
                per_req_ext,
                self.req_states.all_token_ids.gpu,
                self.req_states.total_len.gpu,
            )
        return input_batch

    def _wrap_speculator_propose(speculator, k_wide: int) -> None:
        spec_cls = type(speculator)
        if getattr(spec_cls.propose, "_dsv41_gpu_suffix_wrapped", False):
            return
        orig_propose = spec_cls.propose
        kernel = _get_triton_kernel()
        factor_num = int(round(cfg.factor * 4))
        factor_den = 4
        max_ext_const = max(4, cfg.max_extra)

        @functools.wraps(orig_propose)
        def wrapped_propose(
            spec_self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync=None,
            dummy_run: bool = False,
            skip_attn_for_dummy_run: bool = False,
            mm_inputs=None,
            is_profile: bool = False,
        ):
            import torch

            pending = getattr(spec_self, "_dsv41_gpu_suffix_pending", None)
            spec_self._dsv41_gpu_suffix_pending = None

            skip_b2 = False
            if (
                pending is not None
                and not dummy_run
                and not skip_attn_for_dummy_run
                and not is_profile
                and not torch.cuda.is_current_stream_capturing()
            ):
                max_ext, per_req_ext, all_token_ids_gpu, total_len_gpu = pending
                if max_ext > 4 and cfg.skip_b2_on_wide:
                    # Skip 3-layer Block-2 draft forward on wide suffix-copy steps!
                    skip_b2 = True
                    spec_self._dsv41_b2_pending = (False, ())
            else:
                max_ext = 0
                per_req_ext = ()
                all_token_ids_gpu = None
                total_len_gpu = None

            out = orig_propose(
                spec_self,
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync=dp_sync,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
            )

            if (
                max_ext <= 4
                or all_token_ids_gpu is None
                or dummy_run
                or skip_attn_for_dummy_run
                or is_profile
                or torch.cuda.is_current_stream_capturing()
            ):
                if (
                    not dummy_run
                    and not skip_attn_for_dummy_run
                    and not is_profile
                    and not torch.cuda.is_current_stream_capturing()
                    and hasattr(input_batch, "idx_mapping")
                ):
                    try:
                        import dspark_adaptive as _dsv41_av

                        _dsv41_av.reset_block2_cap(input_batch.idx_mapping)
                    except Exception:
                        pass
                return out

            k_base = int(spec_self.num_speculative_steps)
            r = int(out.shape[0])
            if len(per_req_ext) != r or k_base <= 0 or k_base > 8:
                return out

            kw = max(k_wide, int(out.shape[1]))
            # Ensure output buffer has width kw
            if out.shape[1] < kw:
                wbuf = getattr(spec_self, "_dsv41_gsfx_wide_buf", None)
                if wbuf is None or wbuf.shape[0] < r or wbuf.shape[1] != kw:
                    wbuf = torch.zeros((max(spec_self.max_num_reqs, r), kw), dtype=out.dtype, device=out.device)
                    spec_self._dsv41_gsfx_wide_buf = wbuf
                wbuf[:r, : out.shape[1]].copy_(out)
                if out.shape[1] < kw:
                    wbuf[:r, out.shape[1] : kw].zero_()
                wide_out = wbuf[:r]
            else:
                wide_out = out

            dev = wide_out.device
            max_r = max(spec_self.max_num_reqs, r)
            rk_buf = getattr(spec_self, "_dsv41_gsfx_rk", None)
            if rk_buf is None or rk_buf.shape[0] < max_r:
                rk_buf = torch.empty((max_r,), dtype=torch.int32, device=dev)
                cap_buf = torch.empty((max_r,), dtype=torch.int32, device=dev)
                mlen_buf = torch.empty((max_r,), dtype=torch.int32, device=dev)
                spec_self._dsv41_gsfx_rk = rk_buf
                spec_self._dsv41_gsfx_cap = cap_buf
                spec_self._dsv41_gsfx_mlen = mlen_buf
            else:
                cap_buf = spec_self._dsv41_gsfx_cap
                mlen_buf = spec_self._dsv41_gsfx_mlen

            rk_buf[:r].copy_(torch.tensor(per_req_ext, dtype=torch.int32, device="cpu"), non_blocking=True)

            # Use Block-1 drafts (out[:, :k_base]) as exact query tail
            kernel[(r,)](
                input_batch.idx_mapping,
                all_token_ids_gpu,
                all_token_ids_gpu.stride(0),
                total_len_gpu,
                wide_out,
                wide_out.stride(0),
                rk_buf,
                wide_out,
                wide_out.stride(0),
                cap_buf,
                mlen_buf,
                int(cfg.min_match),
                int(factor_num),
                int(factor_den),
                int(cfg.max_hist),
                overwrite_miss=1 if skip_b2 else 0,
                k_base=k_base,
                k_wide=kw,
                MAX_EXT=max_ext_const,
                BLOCK_S=1024,
            )

            if skip_b2:
                try:
                    import dspark_adaptive as _dsv41_av

                    _dsv41_av.set_block2_cap(cap_buf[:r], input_batch.idx_mapping)
                except Exception:
                    pass
                spec_self._dsv41_b2_tail_dirty = True
            else:
                try:
                    import dspark_adaptive as _dsv41_av

                    _dsv41_av.reset_block2_cap(input_batch.idx_mapping)
                except Exception:
                    pass
            return wide_out

        wrapped_propose._dsv41_gpu_suffix_wrapped = True
        spec_cls.propose = wrapped_propose

    @functools.wraps(orig_load_model)
    def wrapped_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        k_wide = _widen_runner_buffers(self, cfg, log=log)
        if k_wide > 0 and getattr(self, "speculator", None) is not None:
            _wrap_speculator_propose(self.speculator, k_wide)
            log(
                f"{LOG_ENGAGED_WORKER} (k_base={self.num_speculative_steps}, "
                f"k_wide={k_wide}, max_hist={cfg.max_hist}, skip_b2={cfg.skip_b2_on_wide})",
                flush=True,
            )
        return res

    GPUModelRunner.prepare_inputs = wrapped_prepare
    GPUModelRunner.load_model = wrapped_load_model
    GPUModelRunner._dsv41_gpu_suffix_worker = True
    return "armed"
