"""Render a bench/decode run as a markdown table (the numbers the PR body quotes).

    python3 -m bench.decode.report            # bench/decode/results/gfx1100-decode.jsonl
    python3 -m bench.decode.report --jsonl DIR/FILE --hk hk.strip,hk.swept
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jsonl", default=str(HERE / "results" / "gfx1100-decode.jsonl"))
    ap.add_argument("--hk", default="hk.plan,hk.swept")
    args = ap.parse_args(argv)

    hk = args.hk.split(",")
    rows = [json.loads(l) for l in Path(args.jsonl).read_text().splitlines() if l.strip()]
    done = [r for r in rows if r["kind"] != "skip"]

    for task in ("attention", "gemv"):
        rs = [r for r in done if r["kind"] == task]
        if not rs:
            continue
        names = sorted({a for r in rs for a in r["us"]},
                       key=lambda a: (not a.startswith("hk."), a))
        print(f"\n### {task}\n")
        head = "shape | bytes | " + " | ".join(names) + " | hk / best baseline"
        print("| " + head + " |")
        print("|" + "---|" * (len(names) + 3))
        for r in rs:
            sh = r["shape"]
            tag = f"ctx {sh['ctx']}" if task == "attention" else f"{sh['n']}x{sh['k']}"
            bts = (r.get("kv_bytes") or r.get("bytes", 0)) / 1e6
            cells = []
            for a in names:
                if a in r["us"]:
                    cells.append(f"{r['us'][a]:.1f} µs ({r['gbs'][a]:.0f} GB/s)")
                else:
                    cells.append("—")
            ratio = r.get("hk_best_over_baseline")
            print(f"| {tag} | {bts:.0f} MB | " + " | ".join(cells)
                  + f" | {ratio:.3f}× |" if ratio else
                  f"| {tag} | {bts:.0f} MB | " + " | ".join(cells) + " | — |")
        skipped = [r for r in rows if r["kind"] == "skip"]
        if skipped:
            print("\nSkipped (the card's VRAM was already held by another process):")
            for r in skipped:
                sh = r["shape"]
                tag = f"ctx {sh['ctx']}" if "ctx" in sh else f"{sh['n']}x{sh['k']}"
                print(f"- {tag}: {r['reason']}")
        picks = {a: None for a in names}
        for r in rs:
            for a, v in (r.get("picks") or {}).items():
                picks[a] = v
        used = {a: v for a, v in picks.items() if v}
        if used:
            print("\nSchedules each swept arm ran:")
            for a, v in used.items():
                print(f"- {a}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
