"""The Triton baseline for the M=1 GEMV: each program a group of output rows,
fp32 accumulate across K, W row-major (N, K) as F.linear holds it.  Its schedule
(BLOCK_K, GROUP, num_warps, num_stages) is swept by the caller, so the number
compared is Triton's best, not its default.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def gemv_kernel(X, W, O, n, k, GROUP: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * GROUP + tl.arange(0, GROUP)
    acc = tl.zeros([GROUP, BLOCK_K], tl.float32)
    for k0 in range(0, k, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + cols)
        w = tl.load(W + rows[:, None] * k + cols[None, :], mask=(rows < n)[:, None], other=0.0)
        acc += w.to(tl.float32) * x.to(tl.float32)[None, :]
    tl.store(O + rows, tl.sum(acc, axis=1), mask=rows < n)


SCHEDULES = [(bk, gr, wp, st) for bk in (256, 512, 1024) for gr in (1, 2, 4, 8)
             for wp in (4, 8) for st in (2, 4)]


def triton_gemv(x, w, out_f32):
    """(call, pick) over x (K,) and w (N, K); the output is fp32 (N)."""
    n, k = w.shape
    best = None
    for bk, gr, wp, st in SCHEDULES:
        try:
            def call(bk=bk, gr=gr, wp=wp, st=st):
                gemv_kernel[(triton.cdiv(n, gr),)](x, w, out_f32, n, k, GROUP=gr, BLOCK_K=bk,
                                                   num_warps=wp, num_stages=st)
            call()
            torch.cuda.synchronize()
            t = _quick(call, 6)
            if best is None or t < best[0]:
                best = (t, call, {"block_k": bk, "group": gr, "warps": wp, "stages": st})
        except Exception:
            continue
    if best is None:
        return None, None
    return best[1], best[2]


def _quick(fn, iters):
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        fn()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return min(ts)
