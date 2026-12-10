"""The Triton baseline for batch-1 paged decode attention.

What a Triton author writes for this problem, and what vLLM's TRITON_ATTN decode
and SGLang's Triton decode do in shape: one program per (split, kv head), the kv
head's GQA group packed into a 16-row query tile so K and V are read once a group
rather than once a query head, a `BLOCK_N`-wide sweep of the KV, fp32 online
softmax in base 2, and per-split fp32 partials plus (m, l) that a second program
folds.  Its own knobs (splits, BLOCK_N, num_warps, num_stages) are swept by the
caller, so the number compared is Triton's best, not its default.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _split(Q, K, V, BT, SL, OP, ML,
           n_split: tl.constexpr, hkv: tl.constexpr, grp: tl.constexpr,
           d: tl.constexpr, page: tl.constexpr, blk_n: tl.constexpr,
           qtile: tl.constexpr, scale_l2e: tl.constexpr):
    s = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.load(SL)
    n_blk = (seq + blk_n - 1) // blk_n
    per = (n_blk + n_split - 1) // n_split
    lo = s * per
    hi = tl.minimum(n_blk, lo + per)

    rows = tl.arange(0, qtile)
    cols = tl.arange(0, d)
    qm = rows < grp
    q = tl.load(Q + (h * grp + rows)[:, None] * d + cols[None, :], mask=qm[:, None], other=0.0)

    m = tl.full([qtile], float("-inf"), tl.float32)
    ell = tl.zeros([qtile], tl.float32)
    acc = tl.zeros([qtile, d], tl.float32)
    kv_stride = hkv * d

    for b in range(lo, hi):
        key = b * blk_n + tl.arange(0, blk_n)
        km = key < seq
        blk, off = key // page, key % page
        kp = blk * 2 * page * kv_stride + off * kv_stride + h * d          # K plane
        vp = kp + page * kv_stride                                          # V plane
        k = tl.load(K + kp[:, None] + cols[None, :], mask=km[:, None], other=0.0)
        s_ = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_l2e
        s_ = tl.where(km[None, :] & qm[:, None], s_, float("-inf"))
        m_new = tl.maximum(m, tl.max(s_, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)               # -inf - -inf is NaN
        alpha = tl.math.exp2(m - m_safe)
        p = tl.math.exp2(s_ - m_safe[:, None])
        ell = ell * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(V + vp[:, None] + cols[None, :], mask=km[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m = m_safe

    ell_safe = tl.where(ell == 0.0, 1.0, ell)
    acc = acc / ell_safe[:, None]
    tl.store(OP + (s * hkv + h) * grp * d + rows[:, None] * d + cols[None, :], acc, mask=qm[:, None])
    tl.store(ML + ((s * hkv + h) * 2 + 0) * 16 + rows, m, mask=qm)
    tl.store(ML + ((s * hkv + h) * 2 + 1) * 16 + rows, ell, mask=qm)


@triton.jit
def _combine(OP, ML, OUT, SL, n_split: tl.constexpr, hkv: tl.constexpr, grp: tl.constexpr,
             d: tl.constexpr, chunk: tl.constexpr, step: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    rows = tl.arange(0, 16)
    cols = c * chunk + tl.arange(0, chunk)
    m2 = tl.full([16], float("-inf"), tl.float32)
    l2 = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, chunk], tl.float32)
    for s0 in range(0, n_split, step):
        ss = s0 + tl.arange(0, step)
        vm = (ss < n_split)[:, None] & (rows < grp)[None, :]
        ms = tl.load(ML + ((ss[:, None] * hkv + h) * 2 + 0) * 16 + rows[None, :],
                     mask=vm, other=float("-inf"))
        ls = tl.load(ML + ((ss[:, None] * hkv + h) * 2 + 1) * 16 + rows[None, :],
                     mask=vm, other=0.0)
        m_new = tl.maximum(m2, tl.max(ms, axis=0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        dlt = ms - m_safe[None, :]
        a_new = tl.math.exp2(dlt) * ls
        a_old = tl.math.exp2(m2 - m_safe)
        l2 = l2 * a_old + tl.sum(a_new, axis=0)
        ob = tl.load(OP + ((ss[:, None, None] * hkv + h) * grp * d
                           + rows[None, :, None] * d + cols[None, None, :]),
                     mask=vm[:, :, None], other=0.0)
        acc = acc * a_old[:, None] + tl.sum(ob.to(tl.float32) * a_new[:, :, None], axis=0)
        m2 = m_safe
    l2 = tl.where(l2 == 0.0, 1.0, l2)
    acc = acc / l2[:, None]
    tl.store(OUT + h * grp * d + rows[:, None] * d + cols[None, :],
             acc.to(OUT.dtype.element_ty), mask=(rows < grp)[:, None])


def triton_decode(sh, T, splits, block_n, warps, stages):
    """(call, out): one decode step of attention, over the caller's cache `T` (the arms share
    one cache: at 128K it is 537 MB, and a schedule sweep that rebuilt it would not fit)."""
    kv, q, bt, sl = T["kv"], T["q"], T["bt"], T["sl"]
    out = torch.zeros(1, sh["kv_heads"], sh["group"], sh["d"], dtype=torch.bfloat16, device="cuda")
    o_part = torch.empty(splits * sh["kv_heads"] * sh["group"] * sh["d"],
                         dtype=torch.bfloat16, device="cuda")
    ml_part = torch.empty(splits * sh["kv_heads"] * 2 * 16, dtype=torch.float32, device="cuda")
    scale_l2e = (1.0 / (sh["d"] ** 0.5)) * LOG2E

    def call():
        _split[(splits, sh["kv_heads"])](
            q, kv, kv, bt, sl, o_part, ml_part, n_split=splits, hkv=sh["kv_heads"],
            grp=sh["group"], d=sh["d"], page=sh["page"], blk_n=block_n, qtile=16,
            scale_l2e=scale_l2e, num_warps=warps, num_stages=stages)
        if splits > 1:
            chunk = min(64, sh["d"])
            _combine[(sh["d"] // chunk, sh["kv_heads"])](
                o_part, ml_part, out, sl, n_split=splits, hkv=sh["kv_heads"], grp=sh["group"],
                d=sh["d"], chunk=chunk, step=min(splits, 8), num_warps=4, num_stages=1)
    return call, out
