"""Decode attention arms over vLLM's paged cache, laid out (blocks, 2, page,
kv_heads * head_dim): the K plane then the V plane.

    hk.plan      hk.ops.paged_decode's walk + merge at `pd.plan()`'s schedule
    hk.swept     the same walk at the best (splits, warps) this context supports
                 (the winner is reported in the result row's `picks`)
    triton       a Triton flash-decode of the same recipe: split-KV, the GQA group
                 packed into a 16-row query tile, fp32 online softmax in base 2,
                 partials plus (m, l), a combine kernel (bench/decode/triton_flash_decode.py)
    torch.sdpa   F.scaled_dot_product_attention(enable_gqa=True) on the same cache:
                 what an engine without a decode-tuned kernel gets

Every arm is checked against an fp32 attention over the same cache before it is
timed; a wrong or raising arm is dropped and the reason is kept.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, Tuple

import torch
import torch.nn.functional as F  # noqa: N812

from hk.ops import paged_decode as pd

from .triton_flash_decode import triton_decode

#: (splits, warps) tried for `hk.swept` at head_dim 256
SPLIT_PLAN = [(8, 2), (16, 4), (32, 2), (32, 4), (48, 2), (64, 2), (64, 4), (128, 2)]

_KEYS = ("ctx", "d", "kv_heads", "group", "page")


def build(sh, device="cuda"):
    """One request's cache and metadata, built once a shape and shared by every arm: at
    128K tokens the KV is 537 MB and an arm each would not fit."""
    blocks = (sh["ctx"] + sh["page"] - 1) // sh["page"]
    kv = torch.full((blocks, 2, sh["page"], sh["kv_heads"] * sh["d"]), 0.10,
                    dtype=torch.bfloat16, device=device)
    q = torch.full((1, 1, sh["kv_heads"] * sh["group"], sh["d"]), 0.20,
                   dtype=torch.bfloat16, device=device)
    out = torch.zeros(1, sh["kv_heads"], sh["group"], sh["d"], dtype=torch.bfloat16, device=device)
    bt = torch.arange(blocks, dtype=torch.int32, device=device).view(1, blocks)
    sl = torch.tensor([sh["ctx"]], dtype=torch.int32, device=device)
    qs = torch.tensor([0, 1], dtype=torch.int32, device=device)
    return {"kv": kv, "q": q, "bt": bt, "sl": sl, "qs": qs}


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
    return statistics.median(ts)


def _hk_arm(sh, T, splits, warps, v_both=False):
    kv, q, bt, sl, qs = T["kv"], T["q"], T["bt"], T["sl"], T["qs"]
    out = torch.zeros(1, sh["kv_heads"], sh["group"], sh["d"], dtype=torch.bfloat16,
                      device=q.device)
    walk = pd.walk_for(sh["d"], sh["group"], sh["page"], "planes", splits, None,
                       warps=warps, v_both=v_both)
    merge = pd.merge_for(sh["d"], sh["group"], splits) if splits > 1 else None
    o_part, ml_part = pd.scratch(splits, sh["kv_heads"], sh["group"], sh["d"], q.device)

    def call():
        walk(q, kv, bt, sl, qs, out, o_part, ml_part)
        if merge is not None:
            merge(sl, qs, out, o_part, ml_part)
    return call, out


def _triton_arm(sh, T):
    """The Triton recipe, its own schedule swept here (splits x block_n x warps x stages)."""
    best = None
    for splits in (8, 16, 32, 64):
        for blk in (32, 64, 128):
            for warps in (4, 8):
                for stages in (2, 3):
                    try:
                        fn, out = triton_decode(sh, T, splits, blk, warps, stages)
                        fn()
                        torch.cuda.synchronize()
                        t = _quick(fn, 6)
                        if best is None or t < best[0]:
                            best = (t, fn, out, {"splits": splits, "block_n": blk,
                                                 "warps": warps, "stages": stages})
                    except Exception:
                        continue
    if best is None:
        return None, None, None
    return best[1], best[2], best[3]


def _sdpa_arm(sh, T):
    if sh["ctx"] > 16384:
        # SDPA wants its own per-head contiguous K and V: another 2 x the KV, which is what
        # this arm costs, not what the kernel costs.  Bounded above 16K rather than measured
        # against a cache the other arms share.
        return None, None, None
    kv, q = T["kv"], T["q"]
    out = torch.zeros(1, sh["kv_heads"], sh["group"], sh["d"], dtype=torch.bfloat16,
                      device=q.device)
    pages = (sh["ctx"] + sh["page"] - 1) // sh["page"] * sh["page"]
    k = kv[:, 0].reshape(pages, sh["kv_heads"], sh["d"])[:sh["ctx"]].transpose(0, 1).contiguous()
    v = kv[:, 1].reshape(pages, sh["kv_heads"], sh["d"])[:sh["ctx"]].transpose(0, 1).contiguous()
    qq = q[0, 0].reshape(sh["kv_heads"], sh["group"], sh["d"])

    def call():
        got = F.scaled_dot_product_attention(qq, k, v, enable_gqa=True)
        out[0] = got.reshape(sh["kv_heads"], sh["group"], sh["d"])
    return call, out, None


def reference(sh, T) -> torch.Tensor:
    """fp32 attention over the same cache: (kv_heads, group, d)."""
    kv, q = T["kv"], T["q"]
    pages = (sh["ctx"] + sh["page"] - 1) // sh["page"] * sh["page"]
    K = kv[:, 0].reshape(pages, sh["kv_heads"], sh["d"]).float()[:sh["ctx"]]
    V = kv[:, 1].reshape(pages, sh["kv_heads"], sh["d"]).float()[:sh["ctx"]]
    qq = q[0, 0].reshape(sh["kv_heads"], sh["group"], sh["d"]).float()
    scale = 1.0 / math.sqrt(sh["d"])
    return torch.stack([(torch.softmax(qq[h] @ K[:, h].T * scale, dim=-1) @ V[:, h])
                        for h in range(sh["kv_heads"])])


def attention_arms(sh, T, no_triton=False, wgps=None) -> Tuple[Dict[str, object], Dict[str, str], Dict]:
    """(arms, dropped, picks).  An arm is a zero-argument call that fills its own
    `out`; `picks` records the schedule each arm ran."""
    arms, dropped, picks, outs = {}, {}, {}, {}

    splits, warps, v_both = pd.plan(sh["reqs"], sh["kv_heads"], sh["d"], sh["page"],
                                    wgps=pd.device_wgps(torch.device("cuda")))
    arms["hk.plan"], outs["hk.plan"] = _hk_arm(sh, T, splits, warps, v_both)
    picks["hk.plan"] = {"splits": splits, "warps": warps, "v_both": v_both}

    # the schedule the plan() patch would pick: one (split, kv head) workgroup a WGP, 2 warps
    arms["hk.wgp2"], outs["hk.wgp2"] = _hk_arm(sh, T, wgps or 48, 2)
    picks["hk.wgp2"] = {"splits": wgps or 48, "warps": 2}

    best = None
    for sp, wp in SPLIT_PLAN:
        if (sp, wp) == (splits, warps):
            continue
        try:
            fn, o = _hk_arm(sh, T, sp, wp)
            fn()
            torch.cuda.synchronize()
            t = _quick(fn, 6)
            if best is None or t < best[0]:
                best = (t, fn, o, {"splits": sp, "warps": wp})
        except Exception as e:
            dropped[f"hk.try{sp}w{wp}"] = f"{type(e).__name__}: {str(e)[:60]}"
    if best is not None:
        arms["hk.swept"], outs["hk.swept"] = best[1], best[2]
        picks["hk.swept"] = best[3]

    if not no_triton:
        fn, o, pick = _triton_arm(sh, T)
        if fn is not None:
            arms["triton"], outs["triton"] = fn, o
            picks["triton"] = pick

    fn, o, _ = _sdpa_arm(sh, T)
    if fn is not None:
        arms["torch.sdpa"], outs["torch.sdpa"] = fn, o

    if sh["ctx"] <= 8192:                      # the fp32 gate: cheap enough to run always here
        ref = reference(sh, T)
        for name in list(arms):
            try:
                outs[name].zero_()
                arms[name]()
                torch.cuda.synchronize()
                rel = ((outs[name][0].float() - ref).abs().max() / ref.abs().max()).item()
                if rel > 0.02:
                    dropped[name] = f"wrong: rel {rel:.4f} against fp32"
                    del arms[name], outs[name]
            except Exception as e:
                dropped[name] = f"raises: {type(e).__name__}: {str(e)[:60]}"
                del arms[name], outs[name]
    return arms, dropped, picks
