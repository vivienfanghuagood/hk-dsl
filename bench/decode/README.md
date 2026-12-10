# The decode benchmark

What a batch-1 decode step's two memory-bound kernels cost, against every baseline that runs on
the same card: **paged decode attention** over 1K–128K tokens, and the **M=1 GEMVs** of the same
model. Both are read-once problems — the weights, and the sequence's K and V — so what is being
measured is how much of the card's read a kernel actually uses, and where an engine loses it.

Shapes come from `Qwen/Qwen3.8-27B`'s `text_config` (hidden 5120, 64 layers of which every 4th is
full attention, 24 query heads × head_dim 256, 4 kv heads → a GQA group of 6, vocab 248320), with
vLLM's page of 16 tokens. Batch 1: the regime where attention's only parallelism is
`kv_heads × splits`, which is what `paged_decode.plan()` decides.

## The arms

| task | arm | what it is |
|---|---|---|
| attention | `hk.plan` | `hk.ops.paged_decode` walk + merge at `plan()`'s schedule (16 splits × 4 warps at head_dim 256) |
| attention | `hk.wgp2` | the same walk at one (split, kv head) workgroup a WGP, 2 warps — the schedule the head_dim-256 plan change proposes |
| attention | `hk.swept` | the same walk at the best (splits, warps) measured here for that context |
| attention | `triton` | a Triton flash-decode of the same recipe (split-KV, the GQA group packed into a 16-row query tile, base-2 online softmax, partials + (m, l), a combine), its own schedule swept: splits × block_n × num_warps × num_stages |
| attention | `torch.sdpa` | `F.scaled_dot_product_attention(enable_gqa=True)` on the same cache — what an engine without a decode-tuned kernel gets. It wants its own per-head contiguous K and V (another 2 × the KV), so it is measured up to 16K only |
| gemv | `torch` | `F.linear` with M=1: hipBLASLt's default heuristic |
| gemv | `tunableop` | the same under PyTorch TunableOp — "hipBLASLt tuned", as a user reaches it |
| gemv | `triton` | a standard autotuned Triton GEMV, schedule swept (`BLOCK_K`, rows a program, warps, stages) |
| gemv | `hk.decode_gemm` | `hk.ops.decode_gemm.matmul` at its own schedule |
| gemv | `hk.strip` | a strip schedule written in hk-dsl (`strip_gemv.py`): each warp streams R rows of W in 16 B-a-lane chunks, fp32 partials reduced once per row, no LDS and no WMMA. Bench-local on purpose — an arm, not a new `hk.ops` name |

Every arm is checked against an fp32 computation before it is timed; a wrong or raising arm is
dropped and the reason kept in the result row. Arms are timed interleaved — 3 sets of 7 rounds,
the arm order rotated each round — an arm's time the median of its per-set medians, with the band
across sets (`docs/performance/method.md`).

## Measured: decode attention, head_dim 256, group 6, batch 1 (W7900D)

`python3 -m bench.decode.run --task attention` → `results/gfx1100-decode.jsonl`, rendered by
`python3 -m bench.decode.report`.

| context | KV to read | hk.plan | hk.wgp2 (48×2) | hk.swept | triton | torch.sdpa | hk / best baseline |
|---|---|---|---|---|---|---|---|
| 1 024 | 4 MB | 30.8 µs (136 GB/s) | **25.5** (164) | 24.9 (168, 32×2) | 35.5 (118) | 133.6 (31) | 1.43× |
| 2 048 | 8 MB | 33.8 (248) | **28.5** (294) | 29.6 (283, 32×2) | 43.3 (194) | 166.3 (50) | 1.52× |
| 4 096 | 17 MB | 39.0 (430) | 33.2 (506) | **33.0** (508, 64×2) | 66.1 (254) | 331.2 (51) | 2.00× |
| 8 192 | 34 MB | 52.9 (634) | **44.0** (762) | 44.0 (762, 64×2) | 96.4 (348) | 1374.1 (24) | 2.19× |
| 16 384 | 67 MB | 89.7 (748) | **62.2** (1079) | 62.2 (1080, 64×2) | 135.1 (497) | 3103.1 (22) | 2.17× |
| 32 768 | 134 MB | 198.6 (676) | 195.1 (688) | 195.3 (687, 32×2) | 304.6 (441) | — | 1.56× |
| 65 536 | 268 MB | 359.7 (746) | 359.2 (747) | **354.2** (758, 32×2) | 542.1 (495) | — | 1.53× |
| 131 072 | 537 MB | 690.5 (778) | 690.2 (778) | **683.4** (786, 64×2) | 1011.6 (531) | — | 1.48× |

`hk.wgp2 / hk.plan`: **1.21× at 1k, 1.19× at 2k, 1.18× at 4k, 1.20× at 8k, 1.44× at 16k, then
level — 1.02× at 32k, 1.00× at 64k, 1.00× at 128k.**

## Measured: M=1 GEMV, the same model's linear layers (W7900D)

| N × K | bytes | hk.strip | triton | hk.decode_gemm | tunableop | torch | hk / best baseline |
|---|---|---|---|---|---|---|---|
| 2048×5120 | 21 MB | **18.6** (1130) | 19.2 (1091) | 22.2 (945) | 41.1 (510) | 45.0 (466) | 1.04× |
| 5120×6144 | 63 MB | 31.6 (1992) | **31.9** (1970) | 37.8 (1665) | 66.7 (944) | 84.7 (743) | 1.01× |
| 12288×5120 | 126 MB | 152.6 (825) | **146.7** (858) | 153.6 (819) | 192.9 (652) | 301.1 (418) | 0.96× |
| 16384×5120 | 168 MB | 216.7 (774) | **213.5** (786) | 226.5 (741) | 241.9 (694) | 384.2 (437) | 0.99× |
| 34816×5120 | 357 MB | **472.2** (755) | 529.6 (673) | 502.8 (709) | — (OOM) | 1180.8 (302) | 1.12× |
| 5120×17408 | 178 MB | 229.4 (777) | **227.8** (783) | 254.3 (701) | 263.9 (676) | 315.4 (565) | 0.99× |

## What it says

- **Attention is where an engine still loses.** A Triton decode kernel written to the standard
  recipe reaches 441–531 GB/s past 32K and 118–497 GB/s below it; the split walk reaches
  688–786 GB/s. At 128K that is 1.48×, at 4K–16K 2.0–2.2×. `torch.sdpa` is not a decode kernel:
  22–51 GB/s, because each query head reads the group's K and V again.
- **head_dim 256's split count is wrong for a small batch, up to about 16K.** `plan()` gives head_dim
  128 one workgroup a WGP with 2 warps, and head_dim 256 `plan_splits` (16) with 4 — 64 workgroups
  on a 48-WGP card. One workgroup a WGP is 1.18–1.44× faster at 4k–16k and level above it, which is
  where the split's own cost (partials the combine reads, each workgroup's prologue) catches up.
- **A GEMV is already at the wall for anyone who writes it directly.** hk's strip schedule and an
  autotuned Triton GEMV are within ±5% of each other at 673–786 GB/s on the DRAM-bound shapes;
  hipBLASLt's default heuristic — what `F.linear` with M=1 reaches — is 1.7–3.9× slower, and
  TunableOp's tuned hipBLASLt is 1.13–1.5× slower. The loss in a serving stack is the M=1 call
  going through a GEMM library, not the choice between two hand-written kernels.
- **Shapes under ~67 MB run from the 96 MB Infinity Cache** (1130–1992 GB/s for the GEMVs, 168–1080
  GB/s for attention): those rows say what the kernel costs on a warm cache, not what DRAM allows.
  The 34816×5120 GEMV and everything from 131 072 tokens of context is DRAM-bound.

## Running it

```bash
python3 -m bench.decode.run --task attention --out bench/decode/results
python3 -m bench.decode.run --task gemv --out bench/decode/results
python3 -m bench.decode.report                    # the tables above
python3 -m bench.decode.run --task attention --only 16384,65536 --sets 3 --rounds 7
```

`--fit` is the fraction of the *free* VRAM a shape's cache may take (default 0.7). A shape whose
cache does not fit is recorded as a `skip` row with the byte counts and the free memory, not
dropped silently.

## Where these numbers came from, and their limits

One W7900D (gfx1100, 48 WGPs, 48 GB), ROCm 7.2.1, torch 2.10.0+rocm7.0, hk-dsl 0.9.26,
Triton 3.6.0, Python 3.12. The card is **shared with another resident process holding ~47 GB of
the VRAM**: several rows are skips for that reason (`34816×5120` and `5120×17408` in one run,
`ctx 131072` in another), and the bands are wider than they would be on a card held by one
process — ±0.2–2.4 µs on the long rows, ±20–30 µs on the largest ones, ±147 µs on the Triton arm
of one GEMV row. Ratios (arm-over-arm) are measured in one process with the arms rotated each
round, so they hold; the absolute microseconds should be re-run on a card that is not shared.
`aiter` is not an arm here: its attention and GEMM kernels target CDNA (gfx942/gfx950), as
`bench/tune/baselines.py` already records, and this is an RDNA3 card.
