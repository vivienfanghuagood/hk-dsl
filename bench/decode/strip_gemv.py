"""A strip schedule for the M=1 GEMV, written in hk-dsl, as a bench arm.

A decode GEMV reads W exactly once, so the only thing a kernel can do is keep the
read at full rate.  Here each warp owns R rows of W and sweeps K in chunks of
32 lanes x 8 bf16 -- one 16 B `buffer_load_dwordx4` a lane, nothing held twice --
accumulating fp32 partials per lane and reducing a row once, after the whole of K.
No LDS staging and no WMMA: for a value read once, staging is an extra copy and
the matrix core's 16-bit row tile duplicates each row.

Bench-local on purpose: it is an arm to judge against, not a new `hk.ops` name.
"""

from __future__ import annotations

import torch
import hk

WAVE = 32
RUN = 8
CHUNK = WAVE * RUN            # 256 columns: one 16 B access a lane


@hk.kernel(grid=lambda p: (hk.cdiv(p.c.cols, p.R * p.warps), 1, 1), name="decode_gemv_strip")
def gemv_strip(x: hk.Tensor[hk.bf16], w: hk.Tensor[hk.bf16], c: hk.Tensor[hk.bf16],
               *, K: hk.Constexpr[int] = 0, warps: int = 16, R: int = 1, U: int = 8):
    S1 = hk.RS(hk.fp32, 1, CHUNK, RUN)
    VX = hk.row_vec(S1)
    n0 = (hk.arch.block_idx.x * warps + hk.arch.warp_id()) * R
    accs = [hk.zeros(S1) for _ in range(R)]
    for t in hk.range(K // CHUNK, unroll=U):
        k0 = t * CHUNK
        xv = x.at[0, k0].load(VX)
        for r in range(R):
            accs[r] += xv * w.at[n0 + r, k0].load(S1, bounded=True)
    for r in range(R):
        c.at[0, n0 + r].store_scalar(hk.as_vec(accs[r].sum(axis=1), S1, uniform=True))


#: the schedules tried for the arm (all build spill-free on gfx1100 at these shapes)
SCHEDULES = [dict(warps=8, R=1, U=8), dict(warps=16, R=1, U=8), dict(warps=16, R=1, U=16),
             dict(warps=4, R=1, U=8), dict(warps=8, R=2, U=8)]


def gemv_strip_arm(x, w, out):
    """(call, pick): the best schedule this (N, K) can take, by a short measurement."""
    n, k = w.shape
    best = None
    for cfg in SCHEDULES:
        if k % CHUNK or n % (cfg["warps"] * cfg["R"]):
            continue
        try:
            kern = gemv_strip.specialize(K=k, **cfg)
            kern(x, w, out)
            torch.cuda.synchronize()
            t = _quick(lambda: kern(x, w, out), 6)
            if best is None or t < best[0]:
                best = (t, kern, cfg)
        except Exception:
            continue
    if best is None:
        return None, None
    kern, cfg = best[1], best[2]
    return (lambda: kern(x, w, out)), cfg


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
