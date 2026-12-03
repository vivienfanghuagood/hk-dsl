"""FP8 GEMMs at the R9700's power cap: sustained, not bursts.

A training step keeps an R9700 at its ~300 W cap, and there the clock drops and the order of two
GEMMs can flip against a short interleaved benchmark, which runs with power headroom. This runs
each variant back to back for BLOCK seconds, round-robin over the variants, ROUNDS times, in one
process, and reports the median TFLOP/s; with --smi IDX it also samples that card's clock and
power once a second (rocm-smi; IDX is rocm-smi's index of the card, not HIP's) and reports their
medians for each variant, so a result can say which power state it was measured in.

Variants: `scaled_mm` (hk.ops.gemm.scaled_mm, per-tensor scales), `raw` (the same tile without
the scale epilogue), `hipblaslt` (torch._scaled_mm). Operands torch.randn * 0.5 in e4m3: the WMMA
rate depends on the data, and constant operands overstate it by about a third.

    python fp8_cap.py --shapes 4096x16384x2048,4096x2048x2048 --block 12 --rounds 3 --smi 2
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import threading
import time

import torch

import hk
import hk.ops.gemm as hg

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="4096x16384x2048,4096x2048x2048,4096x6144x2048,4096x2048x8192")
ap.add_argument("--block", type=float, default=12.0)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--smi", type=int, default=None, help="rocm-smi index of the card, to sample clock/power")
ap.add_argument("--json")
args = ap.parse_args()

samples = []
stop = threading.Event()


def sampler(idx):
    while not stop.is_set():
        out = subprocess.run(["rocm-smi", "-d", str(idx), "--showclocks", "--showpower"],
                             capture_output=True, text=True).stdout
        mhz = [int(x) for x in re.findall(r"sclk clock level: \d+: \((\d+)Mhz\)", out)]
        w = [float(x) for x in re.findall(r"Power \(W\): ([0-9.]+)", out)]
        if mhz and w:
            samples.append((time.time(), mhz[0], w[0]))
        time.sleep(1.0)


if args.smi is not None:
    threading.Thread(target=sampler, args=(args.smi,), daemon=True).start()

raw = hg.gemm_kernel("fp8_cap_raw", op_dtype=hk.fp8e4m3, **hg.FP8_DEFAULT)
blocks = []
torch.manual_seed(0)
for shape in args.shapes.split(","):
    m, n, k = map(int, shape.split("x"))
    a = (torch.randn(m, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    one = torch.ones((), device="cuda")
    c = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    ref = a.float() @ b.float().T
    fns = {"scaled_mm": lambda: hg.scaled_mm(a, b, one, one, out=c), "raw": lambda: raw(a, b, c),
           "hipblaslt": lambda: torch._scaled_mm(a, b.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)}
    for name in ("scaled_mm", "raw"):
        fns[name]()
        torch.cuda.synchronize()
        err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
        assert err < 1e-2, f"{shape} {name}: relative error {err:.2e}"
    del ref
    for f in fns.values():
        for _ in range(5):
            f()
    torch.cuda.synchronize()
    for r in range(args.rounds):
        for name, f in fns.items():
            calls, t0 = 0, time.time()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            while time.time() - t0 < args.block:
                for _ in range(20):
                    f()
                calls += 20
                torch.cuda.synchronize()
            e.record()
            torch.cuda.synchronize()
            ms = s.elapsed_time(e) / calls
            blocks.append(dict(shape=shape, variant=name, round=r, t0=t0, t1=time.time(),
                               tf=2 * m * n * k / ms / 1e9))
stop.set()

print("power state: " + (f"sustained {args.block:g} s blocks, card sampled once a second"
                         if args.smi is not None else f"sustained {args.block:g} s blocks, not sampled"))
for shape in dict.fromkeys(b["shape"] for b in blocks):
    print(f"== {shape}")
    for name in ("scaled_mm", "raw", "hipblaslt"):
        bs = [b for b in blocks if b["shape"] == shape and b["variant"] == name]
        sm = [s for b in bs for s in samples if b["t0"] + 3 <= s[0] <= b["t1"]]
        extra = (f"  {statistics.median(x[2] for x in sm):4.0f} W  {statistics.median(x[1] for x in sm):5.0f} MHz"
                 if sm else "")
        rounds = " ".join("%.0f" % b["tf"] for b in bs)
        print(f"  {name:10s} {statistics.median(b['tf'] for b in bs):6.0f} TF{extra}  rounds {rounds}")
if args.json:
    json.dump(dict(blocks=blocks, samples=samples), open(args.json, "w"))
