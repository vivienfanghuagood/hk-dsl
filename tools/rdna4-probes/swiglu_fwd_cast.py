"""K1 of the fp8 cast fusion: hk.ops.fp8_cast.swiglu_fwd_cast_transpose (Megatron's swiglu forward with fc2's e4m3
input cast fused) against what Megatron-LM with Transformer Engine runs: swiglu (torch.compile, as its jit_fuser)
then TE's Float8Quantizer, rowwise and columnwise. fp8 codes, amax and scale_inv compared, then timed, one process.

    HK_ARCH=gfx1201 python tools/rdna4-probes/swiglu_fwd_cast.py [--no-time]   # needs ROCm transformer_engine
"""
import statistics, sys, torch
import torch.nn.functional as F
import transformer_engine.pytorch as te  # noqa: F401
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
from hk.ops import fp8_cast as H

@torch.compile
def swiglu(y):
    y_1, y_2 = torch.chunk(y, 2, -1)
    return F.silu(y_1) * y_2

def t(f, reps=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); r = []
    for _ in range(7):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps): f()
        e1.record(); torch.cuda.synchronize(); r.append(e0.elapsed_time(e1) / reps)
    return statistics.median(r)

timing = "--no-time" not in sys.argv
for m, f in ((4096, 8192), (2048, 6144), (256, 96), (384, 160)):
    torch.manual_seed(0)
    y = torch.randn(m, 2 * f, device="cuda", dtype=torch.bfloat16) * 2
    for sc in (1.0, 37.0):
        scale = torch.full((1,), sc, device="cuda")
        am_te = torch.zeros(1, device="cuda"); am_hk = torch.zeros(1, device="cuda")
        si = torch.zeros(1, device="cuda")
        q = Float8Quantizer(scale, am_te, tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        x = swiglu(y)
        ref = q(x)
        rw, cw = H.swiglu_fwd_cast_transpose(y, scale, am_hk, scale_inv=si)
        tr, tc = ref._data.view(torch.uint8), ref._transpose.view(torch.uint8)
        hr, hc = rw.contiguous().view(torch.uint8), cw.contiguous().view(torch.uint8)
        nr, nc = (hr != tr).sum().item(), (hc != tc).sum().item()
        dmax = (hr.int() - tr.int()).abs().max().item()
        print(f"M{m} F{f} scale {sc}: row mism {nr}/{tr.numel()} (max code diff {dmax}), col mism {nc}, "
              f"amax te {am_te.item():.6g} hk {am_hk.item():.6g}, scale_inv {si.item():.6g} vs {ref._scale_inv.item():.6g}, "
              f"strides {rw.stride()} {cw.stride()}", flush=True)
    if timing and m >= 2048:
        base = t(lambda: q(swiglu(y)))
        sw = t(lambda: swiglu(y))
        hk_t = t(lambda: H.swiglu_fwd_cast_transpose(y, scale, am_hk))
        by = m * 2 * f * 2 + 2 * m * f
        print(f"   Megatron path {base*1000:.1f} us (swiglu {sw*1000:.1f} + quantize {1000*(base-sw):.1f}); "
              f"hk fused {hk_t*1000:.1f} us ({by/hk_t/1e6:.0f} GB/s) -> {base/hk_t:.2f}x, saves {1000*(base-hk_t):.0f} us/call", flush=True)
