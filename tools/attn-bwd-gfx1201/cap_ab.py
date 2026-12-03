"""fwd+bwd through hk.ops.attn_bwd.attention, the tile-fastest launch vs the causal `heads_fast` schedule (_CAUSAL_SCHEDULES), Megatron SBHD views, sustained blocks at the R9700 power cap, one process, mirrored order.

    HK_ARCH=gfx1201 python tools/attn-bwd-gfx1201/cap_ab.py [BLOCK_SECONDS]   # beside a 1 s rocm-smi power/clock log
"""
import statistics, sys, time, torch
from hk.ops import attn_bwd as A
blk = float(sys.argv[1]) if len(sys.argv) > 1 else 8
SH = {"1.28B": (2, 2048, 16, 16, 128), "1.7B": (1, 2048, 16, 8, 128)}
new_k, old_k = {}, {}
sched = A._CAUSAL_SCHEDULES
def use(which):
    A._KERNELS = new_k if which == "new" else old_k
    A._CAUSAL_SCHEDULES = sched if which == "new" else {}
V = {}
for name, (b, s, h, hkv, d) in SH.items():
    mk = lambda n: torch.randn(s, b, n, d, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    q, k, v = mk(h), mk(hkv), mk(hkv)
    qv, kv, vv = (t.transpose(0, 1) for t in (q, k, v))
    do = torch.randn_like(qv)
    outs = {}
    for which in ("old", "new"):
        use(which)
        outs[which] = torch.autograd.grad(A.attention(qv, kv, vv, causal=True), (q, k, v), do)
    same = all(torch.equal(a, c) for a, c in zip(outs["old"], outs["new"]))
    print(f"{name}: dq/dk/dv bit-identical old vs new: {same}", flush=True)
    for which in ("old", "new"):
        V[f"{name} {which}"] = (lambda which=which, qv=qv, kv=kv, vv=vv, do=do, q=q, k=k, v=v:
                                (use(which), torch.autograd.grad(A.attention(qv, kv, vv, causal=True), (q, k, v), do)))
order = list(V) + list(V)[::-1]
R = {k: [] for k in V}
for key in order:
    f = V[key]; t0 = time.time(); ts = []
    while time.time() < t0 + blk:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); [f() for _ in range(20)]; e1.record(); e1.synchronize(); ts.append(e0.elapsed_time(e1) / 20)
    R[key].append(statistics.median(ts[len(ts) // 8:])); print(f"BLOCK {key} {t0:.1f} {time.time():.1f} {R[key][-1]:.4f}", flush=True)
for key, r in R.items(): print(f"RESULT {key}: {statistics.mean(r):.4f} ms ({' / '.join(f'{x:.4f}' for x in r)})", flush=True)
