"""Flash attention backward for RDNA (gfx1201 first), written in the DSL: dQ, dK and dV.

FA-2's backward, in the orientations hk's forward (`hk.ops.attn`) already uses, so no layout is
new:

  * the forward keeps one more thing, the base-2 log-sum-exp of each query row's scaled scores
    (`attn_kernel(..., lse=True)`), and the backward rebuilds P = exp2(S * scale * log2 e - LSE)
    from it instead of redoing the online softmax;
  * Delta = rowsum(dO . O) per query row, once, before the kernels below (`delta_kernel`);
  * `dq_kernel` is the forward's structure with K and V in LDS and this warp's Q *and* dO in
    registers: S^T = K Q^T and dP^T = V dO^T are [kv, q] col tiles, so LSE and Delta are row
    vectors of them -- one value per query, on the lane axis, as the forward's running max is --
    and dS^T = P^T . (dP^T - Delta) is the B operand of dQ^T += K^T dS^T, with K^T staged
    transposed in LDS the way the forward stages V^T;
  * `dkv_kernel` is the same algebra the other way round, once for dK and once for dV: a
    workgroup owns a block of KV rows and walks the Q blocks; S = Q K^T and dP = dO V^T are
    [q, kv] col tiles (the warp's own K and V in registers as the row-layout B operands), so P
    and dS are B operands of dV^T += dO^T P and dK^T += Q^T dS, with Q^T or dO^T staged
    transposed in LDS.

Measured and not taken: one fused dK/dV kernel. It holds both accumulators (128 VGPRs at head
dim 128), so K and V had to live in LDS, the Q staging could not be prefetched, and its LDS held
a CU to one workgroup: 2.39 ms at the 1.28B trainer's shape (B2 S2048 16x128, causal, R9700),
against 1.10 ms for the two kernels here, which recompute S once more.

The softmax scale enters S once (in log2 units, folded with log2 e as in the forward) and the
outputs once: dQ and dK carry a factor `scale`, dV none.
"""

import math
from typing import Optional

from .. import dsl as hk
from ..types import bf16, fp32
from .attn import _derive

NEG_INF = float("-inf")
LOG2E = math.log2(math.e)


def dq_kernel(name: str, *, head_dim: int = 128, q_block: int = 16, kv_block: int = 32,
              warps: int = 12, causal: bool = False, scale: Optional[float] = None,
              bnhd: bool = False, setprio: bool = True, max_vgprs: int = 256,
              min_occupancy: int = 1, ablate: frozenset = frozenset(),
              do_in_lds: bool = False, prefetch: bool = True, heads_fast: bool = False):
    """dQ for one (head_dim, causal, scale). Arguments: q, k, v, do (bf16, the forward's
    layout), lse and delta (fp32 (B, H, 1, N): base-2 LSE of the scaled scores, rowsum(dO . O)),
    dq (bf16, q's layout). `ablate`: as dkv_kernel's ("stage", "transpose" (K^T), "s_mma",
    "dp_mma", "acc_mma", "softmax", "ds"); timing only.

    `do_in_lds`: this warp's dO rows sit in an LDS slot of its own, read a fragment at a time as
    dP^T's B operand, instead of in registers. gfx1100 holds a 16-bit operand twice (WMMA's
    operands are mirrored across the wave's halves), so Q and dO in registers alone are 128 VGPRs
    at head_dim 128 and the kernel spills; this frees 64 of them for 16 * head_dim * 2 bytes of
    LDS a warp. `prefetch=False` copies each K/V block straight into LDS when it is needed
    instead of holding the next one in registers (the staging buffers' VGPRs, gfx1100).

    `heads_fast`: a one-axis grid with the heads fastest, so every head's longest tile (causal: the
    last Q tiles) launches before any head's short ones; same results (_CAUSAL_SCHEDULES)."""
    d = _derive(head_dim, q_block, kv_block, warps, 16, 2, 2)
    q_tile, d_frags, kv_frags = d["q_tile"], d["d_frags"], d["kv_frags"]
    d_chunks, v_bands, vt_frags = d["d_chunks"], d["v_bands"], d["vt_frags"]
    sc = scale if scale is not None else head_dim ** -0.5
    scale_l2e = sc * LOG2E

    st_k = hk.ST(bf16, kv_block, head_dim)
    st_kt = hk.ST(bf16, head_dim, kv_block)

    ty_q = hk.RT(bf16, 16, 16, "row")          # one d-slice of this warp's Q (and of its dO)
    ty_k = hk.RT(bf16, 16, 16, "row")          # one [kv, d] fragment of K or V
    ty_s = hk.RT(fp32, 16, q_block, "col")     # one [kv, q] fragment of S^T / P^T / dP^T / dS^T
    ty_dq = hk.RT(fp32, 16, q_block, "col")    # one [d, q] fragment of dQ^T
    ty_slab = hk.RT(bf16, 16, 16, "row")       # a [kv, d] slab of K, in flight to K^T
    ty_kt = hk.RT(bf16, 16, 16, "row")         # one [d, kv] fragment of K^T
    ty_vec = hk.row_vec(ty_s)                  # one entry per query

    def body(q: hk.Tensor[bf16], k: hk.Tensor[bf16], v: hk.Tensor[bf16],
             dout: hk.Tensor[bf16], lse: hk.Tensor[fp32], delta: hk.Tensor[fp32],
             dq: hk.Tensor[bf16]):
        g = hk.group(warps)

        k_s = hk.lds.alloc(st_k, name="k_s")
        v_s = hk.lds.alloc(st_k, name="v_s")
        kt_s = hk.lds.alloc(st_kt, name="kt_s")
        if prefetch:
            buf_k = g.stage_buffer(k_s, name="buf_k")
            buf_v = g.stage_buffer(v_s, name="buf_v")
        gr_k = k_s.granules(name="gr_k")
        gr_v = v_s.granules(name="gr_v")
        gr_kt = kt_s.granules(name="gr_kt")
        if do_in_lds:
            do_s = hk.lds.alloc(hk.ST(bf16, 16, head_dim), count=warps, name="do_s")

        b = hk.arch.block_idx.z
        if heads_fast:     # one grid axis, heads fastest: every head's longest tiles dispatch first
            nh = q.cols // head_dim if bnhd else q.depth
            lin = hk.arch.block_idx.x
            head, qb = lin % nh, lin // nh
        else:
            head, qb = hk.arch.block_idx.y, hk.arch.block_idx.x
        n_q = q.rows
        n_kv = k.rows
        if causal:
            qb = hk.cdiv(n_q, q_tile) - 1 - qb      # longest first, as the forward
        if bnhd:
            head_kv = head // ((q.cols // head_dim) // (k.cols // head_dim))
        else:
            head_kv = head // (q.depth // k.depth)

        def at(t, h, row, col):
            if bnhd:
                return t[hk.elem_coord(b, 0, row, h * head_dim + col)]
            return t[hk.elem_coord(b, h, row, col)]

        q_tile_start = hk.max(hk.min(qb * q_tile, n_q - q_tile), 0)
        wid = hk.arch.warp_id()
        q_row = q_tile_start + wid * q_block

        q_r = [at(q, head, q_row, 16 * kk).load(ty_q) for kk in range(d_frags)]
        if do_in_lds:
            gr_do = do_s[hk.arch.warp_id()].granules(name="gr_do")
            for kk in range(d_frags):
                gr_do.store_frag(at(dout, head, q_row, 16 * kk).load(ty_q), 0, kk)
            hk.arch.barrier(drain=True)       # retire the writes (each warp reads only its own slot)
            do_r = None
        else:
            do_r = [at(dout, head, q_row, 16 * kk).load(ty_q) for kk in range(d_frags)]
        lse_v = lse[hk.elem_coord(b, head, 0, q_row)].load(ty_vec)
        dl_v = delta[hk.elem_coord(b, head, 0, q_row)].load(ty_vec)

        dq_c = [hk.zeros(ty_dq) for _ in range(d_frags)]
        k_rows = [hk.zeros(ty_slab) for _ in range(v_bands)]
        c_chunk = wid
        stages_kt = c_chunk < d_chunks if "transpose" not in ablate else False

        kv_blocks = hk.cdiv(n_kv, kv_block)
        if causal:
            kv_blocks = hk.min(kv_blocks, hk.cdiv(q_tile_start + q_tile, kv_block))

        def block_start(kb):
            kb = hk.min(kb, kv_blocks - 1)
            return hk.min(kb * kv_block, n_kv - kv_block)

        def load_kv(kv_start):
            if "stage" in ablate:
                if stages_kt:
                    for w in range(v_bands):
                        at(k, head_kv, kv_start + 16 * w, c_chunk * 16).load(ty_slab,
                                                                             into=k_rows[w])
                return
            if prefetch:
                g.stage(buf_k, at(k, head_kv, kv_start, 0))
                g.stage(buf_v, at(v, head_kv, kv_start, 0))
                if stages_kt:
                    for w in range(v_bands):
                        at(k, head_kv, kv_start + 16 * w, c_chunk * 16).load(ty_slab,
                                                                             into=k_rows[w])

        def commit_kv(kv_start):
            hk.arch.vm_wait(0)
            if "stage" in ablate:
                pass
            elif prefetch:
                g.commit(k_s, buf_k)
                g.commit(v_s, buf_v)
            else:
                g.load(k_s, at(k, head_kv, kv_start, 0))
                g.load(v_s, at(v, head_kv, kv_start, 0))
                if stages_kt:     # K^T's slabs, now rather than a block ahead
                    for w in range(v_bands):
                        at(k, head_kv, kv_start + 16 * w, c_chunk * 16).load(ty_slab,
                                                                             into=k_rows[w])
            if stages_kt:
                for w in range(v_bands):
                    k_t = hk.transpose_sep(k_rows[w])
                    for t in range(vt_frags):
                        gr_kt.store_frag(k_t, c_chunk * vt_frags + t, w)

        def block_math(kv_start, skip):
            with hk.scope():
                s_f = [hk.zeros(ty_s) for _ in range(kv_frags)]
                # ---- S^T = K . Q^T ----------------------------------------------------
                for kk in range(d_frags if "s_mma" not in ablate else 0):
                    for n0 in range(0, kv_frags, 2):
                        k_win = [gr_k.load_frag(n0 + i, kk, ty_k) for i in range(2)]
                        hk.lds.wait_for(*k_win)
                        if setprio:
                            hk.arch.setprio(1)
                        for i in range(2):
                            s_f[n0 + i] += k_win[i] @ q_r[kk].T
                        if setprio:
                            hk.arch.setprio(0)
                for n in range(kv_frags if "softmax" not in ablate else 0):
                    s_f[n] *= scale_l2e
                if causal:
                    dd = q_row - kv_start
                    for n in range(kv_frags if "softmax" not in ablate else 0):
                        s_f[n].triu_(dd - 16 * n, NEG_INF)
                if skip > 0:
                    for n in range(kv_frags if "softmax" not in ablate else 0):
                        s_f[n].upper_fill_(skip - 16 * n, NEG_INF)
                # ---- P^T = exp2(S^T - LSE) -------------------------------------------
                for n in range(kv_frags if "softmax" not in ablate else 0):
                    s_f[n] -= lse_v
                    s_f[n].exp2_()
                # ---- dP^T = V . dO^T --------------------------------------------------
                dp_f = [hk.zeros(ty_s) for _ in range(kv_frags)]
                for kk in range(d_frags if "dp_mma" not in ablate else 0):
                    for n0 in range(0, kv_frags, 2):
                        v_win = [gr_v.load_frag(n0 + i, kk, ty_k) for i in range(2)]
                        if do_in_lds:
                            do_f = gr_do.load_frag(0, kk, ty_q)
                            hk.lds.wait_for(*v_win, do_f)
                        else:
                            do_f = do_r[kk]
                            hk.lds.wait_for(*v_win)
                        if setprio:
                            hk.arch.setprio(1)
                        for i in range(2):
                            dp_f[n0 + i] += v_win[i] @ do_f.T
                        if setprio:
                            hk.arch.setprio(0)
                # ---- dS^T = P^T . (dP^T - Delta); dQ^T += K^T . dS^T ------------------
                for n in range(kv_frags):
                    if "ds" not in ablate:
                        dp_f[n] -= dl_v
                        dp_f[n] *= s_f[n]
                    ds_cvt = dp_f[n].to(bf16)
                    for g0 in range(0, d_frags if "acc_mma" not in ablate else 0, 2):
                        kt_win = [gr_kt.load_frag(g0 + i, n, ty_kt) for i in range(2)]
                        hk.lds.wait_for(*kt_win)
                        if setprio:
                            hk.arch.setprio(1)
                        for i in range(2):
                            dq_c[g0 + i] += kt_win[i] @ ds_cvt
                        if setprio:
                            hk.arch.setprio(0)

        load_kv(block_start(0))
        for kb in range(kv_blocks):
            kv_lo = kb * kv_block
            kv_start = hk.min(kv_lo, n_kv - kv_block)
            skip = kv_lo - kv_start
            hk.arch.barrier()
            commit_kv(kv_start)
            hk.arch.barrier(drain=True)
            load_kv(block_start(kb + 1))
            block_math(kv_start, skip)

        for i, c in enumerate(dq_c):
            c *= sc
            at(dq, head, q_row, 16 * i).store(hk.transpose(c))

    def _grid(p):
        heads = p.q.cols // head_dim if bnhd else p.q.depth
        if heads_fast:
            return (hk.cdiv(p.q.rows, q_tile) * heads, 1, p.q.batch)
        return (hk.cdiv(p.q.rows, q_tile), heads, p.q.batch)

    return hk.kernel(body, warps=warps, grid=_grid, name=name,
                     max_vgprs=max_vgprs, min_occupancy=min_occupancy)




def dkv_kernel(name: str, *, mode: str, head_dim: int = 128, kv_rows: int = 16, q_block: int = 32,
               warps: int = 12, causal: bool = False, scale: Optional[float] = None,
               bnhd: bool = False, setprio: bool = True, max_vgprs: int = 256,
               min_occupancy: int = 1, ablate: frozenset = frozenset(),
               v_in_lds: bool = False, prefetch: bool = True, heads_fast: bool = False):
    """dK (mode="dk") or dV (mode="dv"): `dq_kernel` with the roles of Q and KV swapped. A warp
    owns 16 KV rows -- K (and for dK, V) in registers -- and the workgroup walks the Q blocks,
    staging Q and dO through LDS, prefetched one block ahead exactly as the forward and dQ stage
    K and V. Two kernels rather than one fused dK/dV: the fused one holds both accumulators
    (128 VGPRs at head_dim 128), cannot keep K and V in registers or prefetch, and measured
    ~29 TF; each of these holds one accumulator and recomputes S (dV: S, dV; dK: S, dP, dK).

    Orientation: S = Q K^T and dP = dO V^T are [q, kv] col tiles (the warp's KV rows on the
    lane axis), so LSE and Delta are column vectors of them, and P / dS are the B operands of
    dV^T += dO^T P and dK^T += Q^T dS, with dO^T / Q^T staged transposed in LDS.

    Arguments: q, k, v, do (bf16), lse and delta (fp32 (B, H, 1, N)), out (dk or dv, bf16, k's
    layout). GQA sums over the query heads of a KV head inside the kernel.

    `ablate` (timing only; the results are wrong): stages to delete -- "stage" (Q/dO global
    loads and their LDS commit), "transpose" (the transposed tile's loads and register
    transposes), "s_mma", "dp_mma", "acc_mma" (the three products), "softmax" (scale, mask,
    LSE and exp2), "ds" (Delta and the dS product).

    `v_in_lds` (dK only): this warp's V rows sit in an LDS slot of its own, read a fragment at a
    time as dP's B operand, instead of in registers -- dq_kernel's `do_in_lds`, for gfx1100's
    mirrored operands. `prefetch=False`, `heads_fast`: dq_kernel's (causal: the first KV tiles are
    the longest)."""
    if mode not in ("dk", "dv"):
        raise ValueError(f"mode is 'dk' or 'dv', not {mode!r}")
    if kv_rows != 16:
        raise ValueError("kv_rows: 16 (one fragment a warp)")
    dk_mode = mode == "dk"
    d = _derive(head_dim, kv_rows, q_block, warps, 16, 2, 2)
    kv_tile, d_frags, q_frags = d["q_tile"], d["d_frags"], d["kv_frags"]
    d_chunks, q_bands, t_frags = d["d_chunks"], d["v_bands"], d["vt_frags"]
    sc = scale if scale is not None else head_dim ** -0.5
    scale_l2e = sc * LOG2E

    st_q = hk.ST(bf16, q_block, head_dim)
    st_qt = hk.ST(bf16, head_dim, q_block)

    ty_op = hk.RT(bf16, 16, 16, "row")
    ty_s = hk.RT(fp32, 16, 16, "col")          # one [q, kv] fragment of S / P / dP / dS
    ty_acc = hk.RT(fp32, 16, 16, "col")        # one [d, kv] fragment of dK^T or dV^T
    ty_cv = hk.col_vec(ty_s)                   # one entry per query: a row of S

    def body(q: hk.Tensor[bf16], k: hk.Tensor[bf16], v: hk.Tensor[bf16],
             dout: hk.Tensor[bf16], lse: hk.Tensor[fp32], delta: hk.Tensor[fp32],
             out: hk.Tensor[bf16]):
        g = hk.group(warps)
        # Q is S's A operand in both modes; dO is dP's in dK mode; the transposed tile is
        # Q^T (dK) or dO^T (dV).
        q_s = hk.lds.alloc(st_q, name="q_s")
        buf_q = g.stage_buffer(q_s, name="buf_q") if prefetch else None
        gr_q = q_s.granules(name="gr_q")
        if dk_mode:
            o_s = hk.lds.alloc(st_q, name="do_s")
            buf_o = g.stage_buffer(o_s, name="buf_do") if prefetch else None
            gr_o = o_s.granules(name="gr_do")
        t_s = hk.lds.alloc(st_qt, name="t_s")
        gr_t = t_s.granules(name="gr_t")
        v_lds = dk_mode and v_in_lds
        if v_lds:
            v_slot = hk.lds.alloc(hk.ST(bf16, 16, head_dim), count=warps, name="v_slot")

        b = hk.arch.block_idx.z
        if heads_fast:     # one grid axis, heads fastest: every head's longest (first, causal) tiles dispatch first
            nh = k.cols // head_dim if bnhd else k.depth
            lin = hk.arch.block_idx.x
            head_kv, kb = lin % nh, lin // nh
        else:
            head_kv, kb = hk.arch.block_idx.y, hk.arch.block_idx.x
        n_q = q.rows
        n_kv = k.rows
        if bnhd:
            group = (q.cols // head_dim) // (k.cols // head_dim)
        else:
            group = q.depth // k.depth

        def at(t, h, row, col):
            if bnhd:
                return t[hk.elem_coord(b, 0, row, h * head_dim + col)]
            return t[hk.elem_coord(b, h, row, col)]

        kv_tile_start = hk.max(hk.min(kb * kv_tile, n_kv - kv_tile), 0)
        wid = hk.arch.warp_id()
        kv_row = kv_tile_start + wid * 16

        k_r = [at(k, head_kv, kv_row, 16 * kk).load(ty_op) for kk in range(d_frags)]
        if v_lds:
            gr_vs = v_slot[hk.arch.warp_id()].granules(name="gr_vs")
            for kk in range(d_frags):
                gr_vs.store_frag(at(v, head_kv, kv_row, 16 * kk).load(ty_op), 0, kk)
            hk.arch.barrier(drain=True)       # retire the writes (each warp reads only its own slot)
        elif dk_mode:
            v_r = [at(v, head_kv, kv_row, 16 * kk).load(ty_op) for kk in range(d_frags)]
        acc = [hk.zeros(ty_acc) for _ in range(d_frags)]
        t_rows = [hk.zeros(ty_op) for _ in range(q_bands)]
        c_chunk = wid
        stages_t = c_chunk < d_chunks if "transpose" not in ablate else False
        src_t = q if dk_mode else dout        # what is staged transposed

        q_blocks = hk.cdiv(n_q, q_block)
        qb0 = 0
        if causal:
            qb0 = kv_tile_start // q_block    # earlier Q blocks see none of these KV rows

        def block_start(h, qi):
            qi = hk.min(qi, q_blocks - 1)
            return hk.min(qi * q_block, n_q - q_block)

        def load_q(h, q_start):
            if "stage" in ablate:
                if stages_t:
                    for w in range(q_bands):
                        at(src_t, h, q_start + 16 * w, c_chunk * 16).load(ty_op, into=t_rows[w])
                return
            if prefetch:
                g.stage(buf_q, at(q, h, q_start, 0))
                if dk_mode:
                    g.stage(buf_o, at(dout, h, q_start, 0))
                if stages_t:
                    for w in range(q_bands):
                        at(src_t, h, q_start + 16 * w, c_chunk * 16).load(ty_op, into=t_rows[w])

        def commit_q(h, q_start):
            hk.arch.vm_wait(0)
            if "stage" in ablate:
                pass
            elif prefetch:
                g.commit(q_s, buf_q)
                if dk_mode:
                    g.commit(o_s, buf_o)
            else:
                g.load(q_s, at(q, h, q_start, 0))
                if dk_mode:
                    g.load(o_s, at(dout, h, q_start, 0))
                if stages_t:      # the transposed tile's rows, now rather than a block ahead
                    for w in range(q_bands):
                        at(src_t, h, q_start + 16 * w, c_chunk * 16).load(ty_op, into=t_rows[w])
            if stages_t:
                for w in range(q_bands):
                    tt = hk.transpose_sep(t_rows[w])
                    for t in range(t_frags):
                        gr_t.store_frag(tt, c_chunk * t_frags + t, w)

        def block_math(h, q_start, skip):
            with hk.scope():
                # ---- S = Q . K^T, P = exp2(S - LSE) ------------------------------------
                s_f = [hk.zeros(ty_s) for _ in range(q_frags)]
                q_keep = None
                for kk in range(d_frags if "s_mma" not in ablate else 0):
                    for n0 in range(0, q_frags, 2):
                        if "lds" in ablate and q_keep is not None:
                            q_win = q_keep
                        else:
                            q_win = [gr_q.load_frag(n0 + i, kk, ty_op) for i in range(2)]
                            q_keep = q_win
                        hk.lds.wait_for(*q_win)
                        if setprio:
                            hk.arch.setprio(1)
                        for i in range(2):
                            s_f[n0 + i] += q_win[i] @ k_r[kk].T
                        if setprio:
                            hk.arch.setprio(0)
                for n in range(q_frags if "softmax" not in ablate else 0):
                    s_f[n] *= scale_l2e
                    if causal:
                        # rows q = q_start + 16n + r, columns kv = kv_row + c: fill kv > q
                        s_f[n].tril_(kv_row - q_start - 16 * n, NEG_INF)
                if skip > 0:
                    for n in range(q_frags if "softmax" not in ablate else 0):
                        s_f[n].upper_fill_(skip - 16 * n, NEG_INF)
                for n in range(q_frags if "softmax" not in ablate else 0):
                    s_f[n] -= lse[hk.elem_coord(b, h, 0, q_start + 16 * n)].load(ty_cv)
                    s_f[n].exp2_()
                if dk_mode:
                    # ---- dP = dO . V^T; dS = P . (dP - Delta) ----------------------------
                    dp_f = [hk.zeros(ty_s) for _ in range(q_frags)]
                    o_keep = None
                    for kk in range(d_frags if "dp_mma" not in ablate else 0):
                        for n0 in range(0, q_frags, 2):
                            if "lds" in ablate and o_keep is not None:
                                o_win = o_keep
                            else:
                                o_win = [gr_o.load_frag(n0 + i, kk, ty_op) for i in range(2)]
                                o_keep = o_win
                            if v_lds:
                                v_f = gr_vs.load_frag(0, kk, ty_op)
                                hk.lds.wait_for(*o_win, v_f)
                            else:
                                v_f = v_r[kk]
                                hk.lds.wait_for(*o_win)
                            if setprio:
                                hk.arch.setprio(1)
                            for i in range(2):
                                dp_f[n0 + i] += o_win[i] @ v_f.T
                            if setprio:
                                hk.arch.setprio(0)
                    for n in range(q_frags if "ds" not in ablate else 0):
                        dp_f[n] -= delta[hk.elem_coord(b, h, 0, q_start + 16 * n)].load(ty_cv)
                        dp_f[n] *= s_f[n]
                    b_f = dp_f
                else:
                    b_f = s_f
                # ---- dK^T += Q^T . dS  |  dV^T += dO^T . P ----------------------------------
                t_keep = None
                for n in range(q_frags if "acc_mma" not in ablate else 0):
                    b16 = b_f[n].to(bf16)
                    for g0 in range(0, d_frags, 2):
                        if "lds" in ablate and t_keep is not None:
                            t_win = t_keep
                        else:
                            t_win = [gr_t.load_frag(g0 + i, n, ty_op) for i in range(2)]
                            t_keep = t_win
                        hk.lds.wait_for(*t_win)
                        if setprio:
                            hk.arch.setprio(1)
                        for i in range(2):
                            acc[g0 + i] += t_win[i] @ b16
                        if setprio:
                            hk.arch.setprio(0)

        for hh in range(group):
            h = head_kv * group + hh
            load_q(h, block_start(h, qb0))
            for qi in range(qb0, q_blocks):
                q_lo = qi * q_block
                q_start = hk.min(q_lo, n_q - q_block)
                skip = q_lo - q_start
                hk.arch.barrier()
                commit_q(h, q_start)
                hk.arch.barrier(drain=True)
                load_q(h, block_start(h, qi + 1))
                block_math(h, q_start, skip)

        for i, c in enumerate(acc):
            if dk_mode:
                c *= sc
            at(out, head_kv, kv_row, 16 * i).store(hk.transpose(c))

    def _grid(p):
        heads = p.k.cols // head_dim if bnhd else p.k.depth
        if heads_fast:
            return (hk.cdiv(p.k.rows, kv_tile) * heads, 1, p.k.batch)
        return (hk.cdiv(p.k.rows, kv_tile), heads, p.k.batch)

    return hk.kernel(body, warps=warps, grid=_grid, name=name,
                     max_vgprs=max_vgprs, min_occupancy=min_occupancy)




def delta_kernel(name: str, *, head_dim: int = 128, warps: int = 4, bnhd: bool = False):
    """Delta = rowsum(dO . O) in fp32, the backward's per-row constant: o and do (bf16, the
    forward's layout) -> delta, fp32 (B, H, 1, N_pad) with N_pad a multiple of 16 * warps
    (rows past N read zeros and write zeros there, which nothing reads). 16 rows a warp."""
    ty = hk.RT(bf16, 16, head_dim, "row")
    rows = 16 * warps

    def body(o: hk.Tensor[bf16], dout: hk.Tensor[bf16], delta: hk.Tensor[fp32]):
        b = hk.arch.block_idx.z
        head, blk = hk.arch.block_idx.y, hk.arch.block_idx.x
        row = blk * rows + hk.arch.warp_id() * 16

        def at(t):
            if bnhd:
                return t[hk.elem_coord(b, 0, row, head * head_dim)]
            return t[hk.elem_coord(b, head, row, 0)]

        x = at(o).load(ty, bounded=True).to(fp32)
        x *= at(dout).load(ty, bounded=True).to(fp32)
        delta[hk.elem_coord(b, head, 0, row)].store(x.sum(axis=1))

    def _grid(p):
        heads = p.o.cols // head_dim if bnhd else p.o.depth
        return (hk.cdiv(p.o.rows, rows), heads, p.o.batch)

    return hk.kernel(body, warps=warps, grid=_grid, name=name)




#: Rows of the delta kernel's workgroup; LSE and Delta are padded to a multiple of it.
DELTA_WARPS = 4
#: Archs the backward is built and checked on.
ARCHES = ("gfx1201", "gfx1100")
HEAD_DIMS = (64, 128)
#: The shortest sequence every kernel's tile fits in: the forward's and the backward's 192-row
#: tiles (12 warps x 16 rows). A tile is moved back to end on the last row, so it needs that many.
MIN_SEQ = 192

_KERNELS: dict = {}
_FWD: dict = {}


#: Per (arch, head_dim) schedule changes from the kernels' defaults. gfx1100 holds a 16-bit WMMA
#: operand twice (mirrored across the wave's halves), so at head_dim 128 the dQ and dK kernels
#: spill with two operands resident in registers (154 and 180 VGPRs over). There each keeps its
#: second operand (dO, V) in an LDS slot a warp, copies K/V or Q/dO blocks into LDS when needed
#: rather than a block ahead in registers, and runs 8 warps (the slots' LDS): 239-253 VGPRs, no
#: scratch.
_SCHEDULES = {
    ("gfx1100", 128): dict(dq=dict(warps=8, do_in_lds=True, prefetch=False),
                           dk=dict(warps=8, v_in_lds=True, prefetch=False)),
}

#: Causal-only changes on top of _SCHEDULES. Under a causal mask the first KV tiles (dK, dV) and
#: the last Q tiles (dQ) walk the most blocks; launched tile-fastest, a short grid -- Qwen3-1.7B's
#: 8 KV heads x 11 tiles = 88 workgroups on the R9700's 64 CUs -- starts the long tiles of its last
#: heads after short ones, and the kernel ends one long tile after that. `heads_fast` launches
#: every head's longest tile first. Same results bit for bit; at the training power cap (300 W)
#: per call: 1.7B (B1, 16/8 GQA) dK 0.382 -> 0.322 ms, dV 0.339 -> 0.255, dQ 0.365 -> 0.304 (with
#: 8 warps); 1.28B (B2 folded, 16/16) dK 0.680 -> 0.630, dV 0.461 -> 0.416, dQ 0.698 -> 0.623.
_CAUSAL_SCHEDULES = {
    ("gfx1201", 128): dict(dq=dict(heads_fast=True, warps=8), dk=dict(heads_fast=True),
                           dv=dict(heads_fast=True)),
}


def _kernels(head_dim: int, causal: bool, scale: Optional[float], n: int):
    """The forward (with LSE) for a length-n call and the four backward kernels, built once.
    Only the forward's tiling depends on n; the backward's does not."""
    from . import attn as _attn  # noqa: PLC0415

    default = scale is None or abs(scale - head_dim ** -0.5) < 1e-12
    sc = None if default else float(scale)
    til = _attn._tiling(head_dim, causal, n)
    key = (head_dim, causal, sc)
    sfx = f"d{head_dim}{'_causal' if causal else ''}"
    if not default:
        import struct  # noqa: PLC0415
        sfx += f"_s{struct.unpack('<Q', struct.pack('<d', sc))[0]:016x}"
    k = _KERNELS.get(key)
    if k is None:
        from ..target import current_arch  # noqa: PLC0415

        sch = {kind: dict(v) for kind, v in _SCHEDULES.get((current_arch(), head_dim), {}).items()}
        if causal:
            for kind, v in _CAUSAL_SCHEDULES.get((current_arch(), head_dim), {}).items():
                sch.setdefault(kind, {}).update(v)
        k = _KERNELS[key] = dict(
            delta=delta_kernel(f"attn_bwd_delta_bnhd_d{head_dim}", head_dim=head_dim,
                               warps=DELTA_WARPS, bnhd=True),
            dq=dq_kernel(f"attn_bwd_dq_bnhd_{sfx}", head_dim=head_dim, causal=causal, scale=sc,
                         bnhd=True, **sch.get("dq", {})),
            dk=dkv_kernel(f"attn_bwd_dk_bnhd_{sfx}", mode="dk", head_dim=head_dim,
                          causal=causal, scale=sc, bnhd=True, **sch.get("dk", {})),
            dv=dkv_kernel(f"attn_bwd_dv_bnhd_{sfx}", mode="dv", head_dim=head_dim,
                          causal=causal, scale=sc, bnhd=True, **sch.get("dv", {})))
    fk = key + (bool(til),)
    if fk not in _FWD:
        _FWD[fk] = _attn.attn_kernel(f"attn_fwd_lse_bnhd_{sfx}{'_tiled' if til else ''}",
                                  head_dim=head_dim, causal=causal, scale=sc, lse=True,
                                  bnhd=True, **til)
    return dict(k, fwd=_FWD[fk])


def _bnhd(t):
    """(B, S, H, D) -> the (B, 1, S, H * D) global the bnhd kernels address: in place when H and
    D are contiguous and the batch is S rows apart (a BSHD tensor, or a slice of a fused QKV
    one along its heads) or there is one batch (SBHD at B = 1, Megatron's micro-batch of one,
    whose batch stride is never used); otherwise (SBHD at B > 1, say) a BSHD copy."""
    b, s, h, d = t.shape
    if not (t.stride(3) == 1 and t.stride(2) == d and (b == 1 or t.stride(0) == s * t.stride(1))):
        t = t.contiguous()
    t = t.flatten(2).unsqueeze(1)
    if b == 1:
        # the runtime takes a batch stride of depth x rows x row stride; at B = 1 it is unused
        t = t.as_strided(t.shape, (s * t.stride(2), s * t.stride(2), t.stride(2), 1))
    return t


def _is_sbhd(t) -> bool:
    """A (B, S, H, D) view of SBHD memory -- Megatron's layout -- with B > 1: batch next to the
    heads, D-contiguous heads."""
    b, s, h, d = t.shape
    return b > 1 and t.stride(3) == 1 and t.stride(2) == d and t.stride(0) == h * d


def _as_sbhd(t):
    """t itself if _is_sbhd, else a copy laid out SBHD (returned as the same (B, S, H, D) view)."""
    return t if _is_sbhd(t) else t.transpose(0, 1).contiguous().transpose(0, 1)


def _fold(t):
    """An SBHD (B, S, H, D) view as one batch of B * H heads, (1, S, B * H, D), in place: head
    b * H + h of the fold is head h of batch b. Attention never mixes batches or heads, and GQA's
    head map survives it (query head b * H + h reads KV head b * H_kv + h // (H / H_kv))."""
    b, s, h, d = t.shape
    return t.as_strided((1, s, b * h, d), (s * t.stride(1), t.stride(1), d, 1))


def _empty_sbhd(b: int, s: int, h: int, d: int, like):
    import torch  # noqa: PLC0415

    return torch.empty(s, b, h, d, device=like.device, dtype=like.dtype).transpose(0, 1)


def _pad(n: int) -> int:
    r = 16 * DELTA_WARPS
    return -(-n // r) * r


def why_unsupported(q, k, v) -> str:
    """Why `attention` cannot run these operands, or ''."""
    import torch  # noqa: PLC0415

    from ..target import current_arch  # noqa: PLC0415

    arch = current_arch()
    if arch not in ARCHES:
        return f"{arch}: the backward is built for {ARCHES}"
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return f"bf16 only, got {q.dtype}/{k.dtype}/{v.dtype}"
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return "expects (B, S, H, D)"
    if k.shape != v.shape:
        return f"k and v must match: {tuple(k.shape)} vs {tuple(v.shape)}"
    b, s, h, d = q.shape
    if k.shape[0] != b or k.shape[3] != d or k.shape[1] != s:
        return f"q {tuple(q.shape)} and k {tuple(k.shape)}: same batch, length and head_dim"
    if d not in HEAD_DIMS:
        return f"head_dim {d}: have {HEAD_DIMS}"
    if k.shape[2] == 0 or h % k.shape[2]:
        return f"GQA needs h_kv to divide h, got {h} and {k.shape[2]}"
    if s < MIN_SEQ:
        return f"sequence {s} is below {MIN_SEQ}, the kernels' tile"
    for t in (q, k, v):
        if t.stride(3) != 1:
            return "the head dimension must be contiguous"
    return ""


class _Attention:
    """torch.autograd.Function, built on first use (hk imports without torch)."""
    fn = None


def _function():
    if _Attention.fn is not None:
        return _Attention.fn
    import torch  # noqa: PLC0415

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, causal, scale):
            b, s, h, d = q.shape
            kn = _kernels(d, causal, scale, s)
            fold = _is_sbhd(q)
            if fold:
                # SBHD at B > 1 (Megatron's micro-batches): one batch of B * H heads, read and
                # written in place; o, dq, dk, dv are allocated SBHD too
                qb, kb, vb = (_bnhd(_fold(_as_sbhd(t))) for t in (q, k, v))
                o = _empty_sbhd(b, s, h, d, q)
                ob = _bnhd(_fold(o))
                lse = torch.empty(1, b * h, 1, _pad(s), device=q.device, dtype=torch.float32)
            else:
                qb, kb, vb = _bnhd(q), _bnhd(k), _bnhd(v)
                o = torch.empty(b, s, h, d, device=q.device, dtype=q.dtype)
                ob = _bnhd(o)
                lse = torch.empty(b, h, 1, _pad(s), device=q.device, dtype=torch.float32)
            kn["fwd"](qb, kb, vb, ob, lse)
            ctx.save_for_backward(qb, kb, vb, o, lse)
            ctx.causal, ctx.scale, ctx.h_kv, ctx.fold = causal, scale, k.shape[2], fold
            return o

        @staticmethod
        def backward(ctx, do):
            qb, kb, vb, o, lse = ctx.saved_tensors
            b, s, h, d = o.shape
            kn = _kernels(d, ctx.causal, ctx.scale, s)
            if ctx.fold:
                dob, ob = _bnhd(_fold(_as_sbhd(do))), _bnhd(_fold(o))
                dq = _empty_sbhd(b, s, h, d, o)
                dk = _empty_sbhd(b, s, ctx.h_kv, d, o)
                dv = _empty_sbhd(b, s, ctx.h_kv, d, o)
                dqb, dkb, dvb = (_bnhd(_fold(t)) for t in (dq, dk, dv))
            else:
                dob, ob = _bnhd(do), _bnhd(o)
                dq = torch.empty(b, s, h, d, device=o.device, dtype=o.dtype)
                dk = torch.empty(b, s, ctx.h_kv, d, device=o.device, dtype=o.dtype)
                dv = torch.empty_like(dk)
                dqb, dkb, dvb = _bnhd(dq), _bnhd(dk), _bnhd(dv)
            delta = torch.empty_like(lse)
            kn["delta"](ob, dob, delta)
            kn["dq"](qb, kb, vb, dob, lse, delta, dqb)
            kn["dk"](qb, kb, vb, dob, lse, delta, dkb)
            kn["dv"](qb, kb, vb, dob, lse, delta, dvb)
            return dq, dk, dv, None, None

    _Attention.fn = Attention
    return Attention


def attention(q, k, v, *, causal: bool = False, scale: Optional[float] = None):
    """Flash attention with a backward, for training: (B, S, H, D) bf16 q and (B, S, H_kv, D)
    k, v (MHA or GQA) -> o (B, S, H, D), differentiable in q, k and v.

    BSHD, the layout a QKV projection writes: q, k and v may be views of one fused (B, S,
    H + 2 H_kv, D) tensor (read in place), and so may views of SBHD memory (Megatron's layout, at
    any batch: read as one batch of B * H heads, with o and the gradients returned in the same
    layout); other strides (heads not D apart) are copied once. Causal is top-left with equal
    lengths.
    `scale` defaults to head_dim ** -0.5. gfx1201 (RDNA4) and gfx1100 (RDNA3), head_dim 64 or
    128, S >= 192. The forward keeps a base-2 log-sum-exp a row (fp32), the
    backward runs a Delta kernel and the dQ, dK and dV kernels; dK and dV of a shared KV head are
    summed over its query heads inside the kernels."""
    why = why_unsupported(q, k, v)
    if why:
        raise ValueError(f"hk.ops.attn_bwd.attention: {why}")
    return _function().apply(q, k, v, causal, scale)


__all__ = ["dq_kernel", "dkv_kernel", "delta_kernel", "attention", "why_unsupported",
           "HEAD_DIMS", "ARCHES", "MIN_SEQ"]
