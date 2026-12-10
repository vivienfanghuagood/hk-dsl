"""Decode-phase benchmark: what a batch-1 decode step's two memory-bound kernels
actually cost on this card, measured against every baseline that runs here.

Two tasks, one method (the project's way: arms interleaved in one process, several
sets of several rounds, an arm's time the median of its per-set medians, with the
band):

  attention  batch-1 paged decode attention over a vLLM-layout cache, contexts
             1K..128K, head_dim 256 with a GQA group of 6 (Qwen3.8-27B's text
             tower): hk's split walk at `paged_decode.plan()`'s schedule, the same
             walk at a swept schedule, a Triton flash-decode of the same recipe,
             and torch's SDPA.

  gemv       the M=1 linear layers of the same model: torch (hipBLASLt default),
             hipBLASLt tuned (TunableOp), a standard autotuned Triton GEMV,
             hk.ops.decode_gemm.matmul, and a strip schedule written in hk-dsl
             (bench-local: an arm, not a new hk.ops name).

Every arm is checked against an fp32 computation before it is timed; an arm that
is wrong is dropped from "best available" with the reason kept.

    python3 -m bench.decode.run --task attention --out bench/decode/results
    python3 -m bench.decode.run --task gemv --out bench/decode/results
    python3 -m bench.decode.run --task attention --only 16384,65536 --sets 3 --rounds 7

Results append one JSON line per (task, shape) to <out>/gfx1100-decode.jsonl.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

from .shapes import ATTENTION, GEMV, KV_BYTES
from .arms_attention import attention_arms
from .arms_gemv import gemv_arms

HERE = Path(__file__).parent


def measure(arms, rounds, sets, iters):
    """Median (and band) per arm: `sets` sets, each with `rounds` rounds in which
    the arm order is rotated, so no arm sits in a consistently quiet or busy slot."""
    out = {a: [] for a in arms}
    order = list(arms)
    for s in range(sets):
        for r in range(rounds):
            order = order[1:] + order[:1]
            for name in order:
                out[name].append(_time(arms[name], iters))
    med, band = {}, {}
    for a, v in out.items():
        per_set = [statistics.median(v[i * rounds:(i + 1) * rounds]) for i in range(sets)]
        med[a] = statistics.median(per_set)
        band[a] = max(per_set) - min(per_set)
    return med, band


def _time(fn, iters):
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="attention", choices=("attention", "gemv"))
    ap.add_argument("--only", default="", help="comma list of contexts (attention) or NxK (gemv)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=0, help="timed calls per round (default: by size)")
    ap.add_argument("--no-triton", action="store_true", help="skip the Triton arms")
    ap.add_argument("--fit", type=float, default=0.7,
                    help="fraction of the free VRAM a shape's cache may take (the card here is "
                         "shared: a shape whose cache does not fit is recorded as a skip)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "gfx1100-decode.jsonl"
    rows = []

    if args.task == "attention":
        shapes = ATTENTION
        for sh in shapes:
            if args.only and sh["ctx"] not in [int(x) for x in args.only.split(",")]:
                continue
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info()[0]
            if KV_BYTES(sh["ctx"], sh["d"], sh["kv_heads"]) > free * args.fit:
                rows.append(_skip(sh, f"{KV_BYTES(sh['ctx'], sh['d'], sh['kv_heads'])/1e6:.0f} MB "
                                     f"does not fit ({free/1e6:.0f} MB free)"))
                continue
            rows.append(_one_attention(sh, args))
    else:
        for sh in GEMV:
            if args.only and f"{sh['n']}x{sh['k']}" not in args.only.split(","):
                continue
            free = torch.cuda.mem_get_info()[0]
            if sh["n"] * sh["k"] * 2 > free * args.fit:
                rows.append(_skip(sh, f"{sh['n']*sh['k']*2/1e6:.0f} MB does not fit "
                                      f"({free/1e6:.0f} MB free)"))
                continue
            rows.append(_one_gemv(sh, args))
        for r in rows:
            if "bytes" not in r:
                continue
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    _print(rows, args.task)
    print(f"\nwrote {len(rows)} row(s) to {path}")
    return 0


def _skip(sh, why):
    return {"kind": "skip", "shape": sh, "reason": why}


def _one_attention(sh, args):
    from .arms_attention import build
    T = build(sh)
    from hk.ops import paged_decode as _pd
    wgps = _pd.device_wgps(torch.device("cuda"))
    arms, bad, picks = attention_arms(sh, T, no_triton=args.no_triton, wgps=wgps)
    live = {a: f for a, f in arms.items() if a not in bad}
    iters = args.iters or (20 if sh["ctx"] <= 8192 else 8)
    med, band = measure(live, args.rounds, args.sets, iters)
    kb = KV_BYTES(sh["ctx"], sh["d"], sh["kv_heads"])
    best = min((t for a, t in med.items() if not a.startswith("hk.")), default=None)
    hk_best = min((t for a, t in med.items() if a.startswith("hk.")), default=None)
    return {"kind": "attention", "shape": sh, "kv_bytes": kb, "sets": args.sets,
            "rounds": args.rounds, "picks": picks, "us": {a: round(t * 1e3, 1) for a, t in med.items()},
            "band_us": {a: round(b * 1e3, 1) for a, b in band.items()},
            "gbs": {a: round(kb / (t * 1e-3) / 1e9, 1) for a, t in med.items()},
            "best_baseline_us": None if best is None else round(best * 1e3, 1),
            "hk_best_over_baseline": None if not best or not hk_best else round(best / hk_best, 3),
            "dropped": bad}


def _one_gemv(sh, args):
    arms, bad, picks = gemv_arms(sh, no_triton=args.no_triton)
    live = {a: f for a, f in arms.items() if a not in bad}
    iters = args.iters or (20 if sh["n"] * sh["k"] <= 64 * 1024 * 1024 else 8)
    med, band = measure(live, args.rounds, args.sets, iters)
    bts = sh["n"] * sh["k"] * 2
    base = min((t for a, t in med.items() if not a.startswith("hk.")), default=None)
    hk_best = min((t for a, t in med.items() if a.startswith("hk.")), default=None)
    return {"kind": "gemv", "shape": sh, "bytes": bts, "sets": args.sets, "rounds": args.rounds,
            "picks": picks,
            "us": {a: round(t * 1e3, 1) for a, t in med.items()},
            "band_us": {a: round(b * 1e3, 1) for a, b in band.items()},
            "gbs": {a: round(bts / (t * 1e-3) / 1e9, 1) for a, t in med.items()},
            "best_baseline_us": None if base is None else round(base * 1e3, 1),
            "hk_best_over_baseline": None if not base or not hk_best else round(base / hk_best, 3),
            "dropped": bad}


def _print(rows, task):
    for r in rows:
        if r["kind"] == "skip":
            print(f"  skip {r['shape']}: {r['reason']}")
            continue
        sh = r["shape"]
        tag = (f"ctx {sh['ctx']}" if task == "attention" else f"{sh['n']}x{sh['k']}")
        print(f"\n{tag}  ({(r.get('kv_bytes') or r.get('bytes', 0)) / 1e6:.0f} MB to read)")
        for a, t in sorted(r["us"].items(), key=lambda kv: kv[1]):
            print(f"   {a:22s} {t:9.1f} us (+-{r['band_us'][a]:5.1f})  {r['gbs'][a]:7.1f} GB/s")
        for a, why in r["dropped"].items():
            print(f"   dropped {a}: {why}")
        if r["hk_best_over_baseline"]:
            print(f"   hk best / best baseline = {r['hk_best_over_baseline']:.3f}x")


if __name__ == "__main__":
    sys.exit(main())
