"""hk's training attention at the R9700's power cap: sustained blocks, not bursts.

A training step holds an R9700 at its ~300 W cap (about 2.6 GHz), where short benchmarks with power
headroom mislead. This runs every variant back to back for --block seconds, round-robin, --rounds
times, in one process, and prints each block's wall-clock span so a host-side power/clock log
(rocm-smi, 1 s) can be joined to it. Variants, per shape (Megatron's layout: SBHD views, causal):

- fb: forward + backward through hk.ops.attn_bwd.attention, as the Megatron hook calls it;
- fwd, delta, dq, dk, dv: each kernel alone, on the operands of one real call;
- dq/dk/dv with one stage deleted (the kernels' `ablate=`; timing only, results wrong), and
  "mma": staging, transposes, softmax and LDS re-reads deleted at once, S and dS kept live, what
  the design's matmuls (and dS) take; every variant's rate must stay under the measured WMMA
  ceiling, or a deletion has taken live work with it;
- references, once: torch.mm bf16 8192^3 on randn (hipBLASLt; the real-data WMMA rate) and a
  1 GiB device copy (bandwidth).

    HK_ARCH=gfx1201 python tools/attn-bwd-gfx1201/cap.py --block 8 --rounds 2

TF counts each kernel's own matmuls (2 B H S^2 D each, halved for causal): fwd 2, dq 3, dk 3, dv 2;
fb counts the standard 2 + 5.
"""
import argparse
import json
import statistics
import time

import torch

from hk.ops import attn_bwd as A

SHAPES = {  # name: B, S, H, H_kv, D
    "1.28B": (2, 2048, 16, 16, 128),
    "1.7B": (1, 2048, 16, 8, 128),
}
# No "ds" cut: deleting dS leaves S unused in dQ and dK, and the compiler then drops the S matmul
# and softmax too, so the share reads ~28% and a matmul-only variant runs 2 of its 3 matmuls.
CUTS = {"dq": ["stage", "transpose", "softmax"],
        "dk": ["stage", "transpose", "softmax", "lds"],
        "dv": ["stage", "transpose", "softmax", "lds"]}
MMA = {"dq": {"s_mma", "dp_mma", "acc_mma"}, "dk": {"s_mma", "dp_mma", "acc_mma"},
       "dv": {"s_mma", "acc_mma"}}
NMM = {"fwd": 2, "dq": 3, "dk": 3, "dv": 2, "fb": 7}


def sbhd(b, s, h, d, grad=False):
    t = torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16)
    return t.requires_grad_(grad).transpose(0, 1) if grad else t.transpose(0, 1)


def operands(b, s, h, hkv, d):
    """The kernels' arguments for one real call, built as attention() builds them."""
    q, k, v = sbhd(b, s, h, d), sbhd(b, s, hkv, d), sbhd(b, s, hkv, d)
    do = sbhd(b, s, h, d)
    kn = A._kernels(d, True, None, s)
    fold = A._is_sbhd(q)
    f = (lambda t: A._bnhd(A._fold(t))) if fold else A._bnhd
    qb, kb, vb, dob = f(q), f(k), f(v), f(do)
    o = A._empty_sbhd(b, s, h, d, q) if fold else torch.empty(b, s, h, d, device="cuda", dtype=q.dtype)
    ob = f(o)
    shp = (1, b * h) if fold else (b, h)
    lse = torch.empty(*shp, 1, A._pad(s), device="cuda", dtype=torch.float32)
    kn["fwd"](qb, kb, vb, ob, lse)
    delta = torch.empty_like(lse)
    kn["delta"](ob, dob, delta)
    dq, dk, dv = torch.empty_like(qb), torch.empty_like(kb), torch.empty_like(vb)
    return kn, dict(qb=qb, kb=kb, vb=vb, ob=ob, dob=dob, lse=lse, delta=delta, dq=dq, dk=dk, dv=dv)


def variants(name, b, s, h, hkv, d):
    kn, t = operands(b, s, h, hkv, d)
    bwd = (t["qb"], t["kb"], t["vb"], t["dob"], t["lse"], t["delta"])
    V = {
        "fwd": lambda: kn["fwd"](t["qb"], t["kb"], t["vb"], t["ob"], t["lse"]),
        "delta": lambda: kn["delta"](t["ob"], t["dob"], t["delta"]),
        "dq": lambda: kn["dq"](*bwd, t["dq"]),
        "dk": lambda: kn["dk"](*bwd, t["dk"]),
        "dv": lambda: kn["dv"](*bwd, t["dv"]),
    }
    q, k, v = sbhd(b, s, h, d, True), sbhd(b, s, hkv, d, True), sbhd(b, s, hkv, d, True)
    do = torch.randn_like(q)
    V["fb"] = lambda: torch.autograd.grad(A.attention(q, k, v, causal=True), (q, k, v), do)
    for kind, cuts in CUTS.items():
        for cut in cuts + ["mma"]:
            ab = frozenset({"stage", "transpose", "softmax", "lds"} & set(CUTS[kind])) \
                if cut == "mma" else frozenset({cut})
            tag = f"{kind}-{cut}"
            nm = f"attn_cap_{kind}_{cut}_d{d}"
            if kind == "dq":
                kk = A.dq_kernel(nm, head_dim=d, causal=True, bnhd=True, ablate=ab)
            else:
                kk = A.dkv_kernel(nm, mode=kind, head_dim=d, causal=True, bnhd=True, ablate=ab)
            out = t[kind]
            V[tag] = lambda kk=kk, out=out: kk(*bwd, out)
    return {f"{name} {k}": f for k, f in V.items()}


def flops(name, key):
    """The kernel's full matmul count (ablated variants too: what the same work would take)."""
    b, s, h, hkv, d = SHAPES[name]
    return 2 * b * h * s * s * d * 0.5 * NMM.get(key.split("-")[0], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=float, default=8.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--only", default="", help="comma list of variant-name substrings")
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.manual_seed(0)
    V = {}
    for name, shp in SHAPES.items():
        V.update(variants(name, *shp))
    n = 8192
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    bb = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
    V["ref gemm8192"] = lambda: torch.mm(a, bb, out=c)
    src = torch.empty(2 ** 29, device="cuda", dtype=torch.int16)
    dst = torch.empty_like(src)
    V["ref copy1GiB"] = lambda: dst.copy_(src)
    if args.only:
        keep = args.only.split(",")
        V = {k: f for k, f in V.items() if any(x in k for x in keep)}
    for f in V.values():
        f()
    torch.cuda.synchronize()
    res = {k: [] for k in V}
    for r in range(args.rounds):
        for key, f in V.items():
            # calls per batch: enough to keep the queue full, timed with events over the block
            t_end = time.time() + args.block
            t0 = time.time()
            ts = []
            while time.time() < t_end:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(20):
                    f()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1) / 20)
            t1 = time.time()
            # drop the first second's batches (clock settling after the switch)
            keep = ts[len(ts) // max(1, int(args.block)):] or ts
            res[key].append(dict(t0=t0, t1=t1, ms=statistics.median(keep)))
            print(f"BLOCK {r} {key} {t0:.1f} {t1:.1f} {statistics.median(keep):.4f} ms", flush=True)
    out = {}
    for key, rr in res.items():
        ms = statistics.median(x["ms"] for x in rr)
        if key.startswith("ref"):
            extra = (2 * n ** 3 / ms / 1e9) if "gemm" in key else (2 * src.numel() * 2 / ms / 1e6)
            unit = "TF" if "gemm" in key else "GB/s"
        else:
            name, var = key.split(" ", 1)
            extra, unit = flops(name, var) / ms / 1e9, "TF"
        out[key] = dict(ms=ms, rate=extra, unit=unit, blocks=rr)
        print(f"RESULT {key}: {ms:.4f} ms ({extra:.0f} {unit})", flush=True)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
