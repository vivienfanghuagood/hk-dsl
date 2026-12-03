"""hk.ops.gemm.scaled_mm, the fp8 GEMM on gfx1201 (hk.ops.gemm's fp8 WMMA, op_dtype=fp8e4m3/fp8e5m2):
against the fp32 product of the same fp8 values, per-tensor and per-row x per-column scales, with
and without a bias, a ragged M; a mixed e5m2 x e4m3 pair; repeatable bit for bit; the refusals."""

from __future__ import annotations

import pytest

from hk.target import current_arch, get_target

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu

if "fp8e4m3" not in get_target(current_arch()).mma or get_target(current_arch()).wave != 32:
    pytest.skip("an fp8 WMMA (gfx1201)", allow_module_level=True)

from hk.ops.gemm import FP8_DEFAULT, scaled_mm  # noqa: E402

FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}


def _operands(m, n, k, dt, seed=0, dt_b=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = (torch.randn(m, k, device="cuda", generator=g) * 0.5).to(FP8[dt])
    b = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(FP8[dt_b or dt])
    return a, b


def _check(y, ref):
    # The fp8 values are exact in fp32 and the accumulation is fp32: what is
    # left is bf16's rounding of C and the order of the sum.
    assert (y.float() - ref).abs().max() / ref.abs().max() < 8e-3


@pytest.mark.parametrize("dt", ["e4m3", "e5m2"])
@pytest.mark.parametrize("m,n,k", [(256, 512, 1024), (77, 256, 512), (4096, 1024, 2048)])
def test_per_tensor_scales(dt, m, n, k):
    a, b = _operands(m, n, k, dt)
    sa, sb = torch.tensor(0.75, device="cuda"), torch.tensor(1.5, device="cuda")
    y = scaled_mm(a, b, sa, sb)
    _check(y, (a.float() @ b.float().T) * 0.75 * 1.5)


@pytest.mark.parametrize("dt", ["e4m3", "e5m2"])
@pytest.mark.parametrize("bias", [False, True])
def test_per_row_and_column_scales(dt, bias):
    m, n, k = 333, 768, 1024
    a, b = _operands(m, n, k, dt, seed=1)
    sa = torch.rand(m, 1, device="cuda") + 0.5
    sb = torch.rand(n, device="cuda") + 0.5
    bb = torch.randn(n, device="cuda", dtype=torch.bfloat16) if bias else None
    y = scaled_mm(a, b, sa, sb, bias=bb)
    ref = (a.float() @ b.float().T) * sa * sb + (bb.float() if bias else 0)
    _check(y, ref)
    assert all(torch.equal(scaled_mm(a, b, sa, sb, bias=bb), y) for _ in range(3))


def test_matches_torch_scaled_mm():
    m, n, k = 512, 1024, 2048
    a, b = _operands(m, n, k, "e4m3", seed=2)
    sa, sb = torch.rand(m, 1, device="cuda") + 0.5, torch.rand(1, n, device="cuda") + 0.5
    y = scaled_mm(a, b, sa, sb)
    t = torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    assert (y.float() - t.float()).abs().max() / t.float().abs().max() < 8e-3


@pytest.mark.parametrize("dt,dt_b", [("e5m2", "e4m3"), ("e4m3", "e5m2")])
@pytest.mark.parametrize("m,n,k", [(4096, 2048, 6144), (300, 512, 1024)])
def test_mixed_pair(dt, dt_b, m, n, k):
    """A training backward's product: an e5m2 gradient against an e4m3 weight (or the other way)."""
    a, b = _operands(m, n, k, dt, seed=3, dt_b=dt_b)
    sa, sb = torch.tensor(0.75, device="cuda"), torch.tensor(1.25, device="cuda")
    y = scaled_mm(a, b, sa, sb)
    _check(y, (a.float() @ b.float().T) * 0.75 * 1.25)
    t = torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    assert (y.float() - t.float()).abs().max() / t.float().abs().max() < 8e-3


@pytest.mark.parametrize("dt,dt_b", [("e5m2", "e4m3"), ("e4m3", "e4m3")])
def test_pow2_row_stride(dt, dt_b):
    """A whose rows are 16 KB apart takes FP8_POW2's schedule (a view of a wider tensor here; a
    K-16384 operand in a model). Ragged M, both scale forms."""
    m, n, k = 333, 512, 1024
    g = torch.Generator(device="cuda").manual_seed(4)
    wide = (torch.randn(m, 16384, device="cuda", generator=g) * 0.5).to(FP8[dt])
    a = wide[:, 128:128 + k]
    b = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(FP8[dt_b])
    from hk.ops.gemm import _pow2_rows  # noqa: PLC0415
    assert _pow2_rows(a, m, k)
    sa, sb = torch.rand(m, 1, device="cuda") + 0.5, torch.rand(n, device="cuda") + 0.5
    y = scaled_mm(a, b, sa, sb)
    _check(y, (a.float() @ b.float().T) * sa * sb)


@pytest.mark.parametrize("accumulate", [False, True])
def test_fp32_out(accumulate):
    """A weight gradient: dY^T (N, M) e5m2 against X^T (K, M) e4m3, padded rows, into an fp32
    main_grad -- overwritten, or added to."""
    n, k, m = 512, 256, 1024
    g = torch.Generator(device="cuda").manual_seed(5)
    a = (torch.randn(n, m + 64, device="cuda", generator=g) * 0.5).to(FP8["e5m2"])[:, :m]
    b = (torch.randn(k, m, device="cuda", generator=g) * 0.5).to(FP8["e4m3"])
    c = torch.randn(n, k, device="cuda", generator=g)
    sa, sb = torch.tensor(0.5, device="cuda"), torch.tensor(2.0, device="cuda")
    want = (a.float() @ b.float().T) + (c if accumulate else 0)
    got = scaled_mm(a, b, sa, sb, out=c, accumulate=accumulate)
    assert got.data_ptr() == c.data_ptr()
    assert ((got - want).abs().max() / want.abs().max()).item() < 1e-4


@pytest.mark.parametrize("pow2", [False, True], ids=["padded", "pow2"])
def test_bf16_main_grad_accumulate(pow2):
    """A weight gradient into a bf16 main_grad (the precision-aware optimizer): the sum taken in
    fp32 and rounded once, so it equals the fp32 path's result rounded to bf16 except on an exact
    tie (ties away from zero here, to even in torch's cast)."""
    n, k, m = 512, 256, 1024 if not pow2 else 16384
    g = torch.Generator(device="cuda").manual_seed(7)
    a = (torch.randn(n, m + (0 if pow2 else 64), device="cuda", generator=g) * 0.5).to(FP8["e5m2"])[:, :m]
    b = (torch.randn(k, m, device="cuda", generator=g) * 0.5).to(FP8["e4m3"])
    c = (torch.randn(n, k, device="cuda", generator=g) * 4).bfloat16()
    sa, sb = torch.tensor(0.5, device="cuda"), torch.tensor(2.0, device="cuda")
    f32 = scaled_mm(a, b, sa, sb, out=c.float(), accumulate=True)
    got = scaled_mm(a, b, sa, sb, out=c.clone(), accumulate=True)
    assert got.dtype == torch.bfloat16
    # every element that differs from torch's cast of the fp32 sum is an exact tie in that sum
    tie = (f32.view(torch.int32) & 0xFFFF) == 0x8000
    assert not ((got != f32.bfloat16()) & ~tie).any()
    want = (a.float() @ b.float().T) + c.float()
    assert ((got.float() - want).abs().max() / want.abs().max()).item() < 1e-2
    assert torch.equal(got, scaled_mm(a, b, sa, sb, out=c.clone(), accumulate=True))
    with pytest.raises(ValueError):          # a bf16 out is only taken to accumulate into
        scaled_mm(a, b, sa, sb, out=c.clone().float().half(), accumulate=True)


@pytest.mark.parametrize("acc", [None, "f32", "bf16"])
def test_per_tensor_scales_take_the_cached_path_bit_for_bit(acc):
    """One-element scale tensors on the device skip the per-call expand / copy / pad: one kernel
    writes them into cached buffers, on the default stream only. The product is the generic path's
    (Python float scales), bit for bit, and a scale changed in place between calls is read fresh
    (delayed scaling)."""
    m, n, k = 1000, 512, 512
    a, b = _operands(m, n, k, "e5m2", seed=9, dt_b="e4m3")
    sa, sb = torch.tensor(0.75, device="cuda"), torch.tensor(1.25, device="cuda")
    odt = torch.float32 if acc == "f32" else torch.bfloat16
    c0 = torch.randn(m, n, device="cuda").to(odt)
    for _ in range(2):
        got, want = c0.clone(), c0.clone()
        scaled_mm(a, b, sa, sb, out=got, accumulate=bool(acc))
        scaled_mm(a, b, sa.item(), sb.item(), out=want, accumulate=bool(acc))
        assert torch.equal(got, want)
        sa.mul_(2.0)                       # in place, as an amax update would
    # off the default stream the cache is not used: RDNA launches on the null stream, which is not
    # ordered against a side stream's writes to a shared buffer; such a caller keeps per-call buffers
    import hk.ops.gemm as hg

    before = dict(hg._SCALE_BUFS)
    hg._SCALE_BUFS.clear()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        assert not hg._cached_scales_ok(sa, sb, a.device)
    assert hg._cached_scales_ok(sa, sb, a.device)
    hg._SCALE_BUFS.update(before)


def test_eight_kb_power_of_two_rows_take_the_stagger_schedule():
    """A's rows 8 KB apart (fc2's forward at hidden 8192): FP8_DEFAULT with a K stagger, the same
    product in another K order."""
    import hk.ops.gemm as hg

    m, n, k = 512, 256, 8192
    a, b = _operands(m, n, k, "e4m3", seed=11)
    assert hg._stagger_rows(a, m)
    one = torch.ones((), device="cuda")
    _check(scaled_mm(a, b, one, one), a.float() @ b.float().T)


def test_refusals():
    a, b = _operands(128, 256, 512, "e4m3")
    one = torch.ones((), device="cuda")
    with pytest.raises(TypeError):
        scaled_mm(a, b.to(torch.int8), one, one)
    with pytest.raises(TypeError):
        scaled_mm(a.to(torch.bfloat16), b.to(torch.bfloat16), one, one)
    with pytest.raises(ValueError):
        scaled_mm(a[:, : FP8_DEFAULT["k_step"] // 2].contiguous(),
                  b[:, : FP8_DEFAULT["k_step"] // 2].contiguous(), one, one)
    with pytest.raises(ValueError):
        scaled_mm(a, b, torch.ones(7, device="cuda"), one)
