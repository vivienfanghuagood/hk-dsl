"""M=1 decode GEMV arms: what an engine actually calls, and the two tuned ones.

    torch              F.linear with M=1: hipBLASLt's default heuristic
    tunableop          F.linear under PyTorch TunableOp (hipBLASLt solutions searched
                       for this shape at its first call): "hipBLASLt tuned"
    triton             a standard autotuned Triton GEMV (bench/decode/triton_gemv.py)
    hk.decode_gemm     hk.ops.decode_gemm.matmul at its own schedule
    hk.strip           a strip schedule written in hk-dsl (bench/decode/strip_gemv.py)

Checked against an fp32 GEMV before timing.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F  # noqa: N812

from hk.ops import decode_gemm

from .strip_gemv import gemv_strip_arm
from .triton_gemv import triton_gemv

_TUNABLE = {"on": False}


def _torch(x, w, out):
    """hipBLASLt's default heuristic: TunableOp off, as a plain F.linear call is."""
    def call():
        if _TUNABLE["on"]:
            torch.cuda.tunable.enable(False)
            _TUNABLE["on"] = False
        torch.matmul(x, w.T, out=out)
    return call


def _tunableop(x, w, out):
    """F.linear with TunableOp on: hipBLASLt searches this shape's solutions at its
    first call, so the first timed call is the tuned one."""
    def call():
        if not _TUNABLE["on"]:
            torch.cuda.tunable.enable(True)
            torch.cuda.tunable.tuning_enable(True)
            _TUNABLE["on"] = True
        torch.matmul(x, w.T, out=out)
    return call


def gemv_arms(sh, no_triton=False) -> Tuple[Dict[str, object], Dict[str, str], Dict]:
    n, k = sh["n"], sh["k"]
    x = torch.randn(1, k, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / (k ** 0.25)
    out = torch.zeros(1, n, dtype=torch.bfloat16, device="cuda")
    out_f32 = torch.zeros(n, dtype=torch.float32, device="cuda")
    arms, dropped, picks = {}, {}, {}

    arms["torch"], _ = _torch(x, w, out), None
    try:
        arms["tunableop"] = _tunableop(x, w, out)
    except Exception as e:
        dropped["tunableop"] = f"{type(e).__name__}: {str(e)[:60]}"

    if not no_triton:
        fn, pick = triton_gemv(x.view(-1), w, out_f32)
        if fn is None:
            dropped["triton"] = "no schedule built"
        else:
            arms["triton"] = fn
            picks["triton"] = pick

    try:
        arms["hk.decode_gemm"] = lambda: decode_gemm.matmul(x, w, out=out)
    except Exception as e:
        dropped["hk.decode_gemm"] = f"{type(e).__name__}: {str(e)[:60]}"

    fn, pick = gemv_strip_arm(x, w, out)
    if fn is None:
        dropped["hk.strip"] = "no schedule took this shape"
    else:
        arms["hk.strip"] = fn
        picks["hk.strip"] = pick

    # fp32 gate
    ref = (x[0].float() @ w[:min(n, 4096)].float().T)
    scale = ref.abs().max().item()
    outs = {"torch": out, "tunableop": out, "hk.decode_gemm": out}
    for name in list(arms):
        try:
            if name in ("triton",):
                got = out_f32[:min(n, 4096)]
            else:
                out.zero_()
                arms[name]()
                torch.cuda.synchronize()
                got = out[0, :min(n, 4096)].float()
            rel = ((got - ref).abs().max().item()) / max(1e-9, scale)
            if rel > 0.02:
                dropped[name] = f"wrong: rel {rel:.4f} against fp32"
                del arms[name]
        except Exception as e:
            dropped[name] = f"raises: {type(e).__name__}: {str(e)[:60]}"
            del arms[name]
    return arms, dropped, picks
