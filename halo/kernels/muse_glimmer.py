"""Fused Triton kernels for Meta's Muse Glimmer decoder family (softcap selective log-softmax and gated output)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Max packed completion tokens for the single-GEMM in-place Triton head (~2.4 GiB bf16 at 6144 x 202048);
# larger batches seamlessly fall back to Halo's dual-chunked head_logprobs.
MUSE_TRITON_HEAD_MAX_TOKENS = 8192


# ---------------------------------------------------------------------------
# 1. Fused In-Place Triton Softcap + Selective Log-Softmax
# ---------------------------------------------------------------------------
@triton.jit
def _muse_softcap_sel_logsm_fwd_kernel(
    RAW_PTR,
    TGT_PTR,
    LOGP_PTR,
    LSE_PTR,
    stride_m,
    V: tl.constexpr,
    MULT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    INV_SOFTCAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    raw_row = RAW_PTR + row * stride_m
    tgt = tl.load(TGT_PTR + row)

    m_i = -float("inf")
    l_i = 0.0
    tgt_z = 0.0
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    scale = MULT * INV_SOFTCAP * (-2.0 * LOG2E)

    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(raw_row + cols, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        e = tl.math.exp2(ax * scale)
        t_abs = (1.0 - e) / (1.0 + e)
        th = tl.where(x >= 0.0, t_abs, -t_abs)
        z = SOFTCAP * th
        z_masked = tl.where(mask, z, -float("inf"))
        m_blk = tl.max(z_masked, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        l_i = l_i * tl.math.exp2((m_i - m_new) * LOG2E) + tl.sum(
            tl.where(mask, tl.math.exp2((z - m_new) * LOG2E), 0.0), axis=0
        )
        m_i = m_new
        is_t = (cols == tgt) & mask
        tgt_z += tl.sum(tl.where(is_t, z, 0.0), axis=0)

    lse = m_i + tl.math.log2(l_i) * LN2
    tl.store(LSE_PTR + row, lse)
    tl.store(LOGP_PTR + row, tgt_z - lse)


@triton.jit
def _muse_softcap_sel_logsm_bwd_kernel(
    RAW_PTR,
    TGT_PTR,
    LSE_PTR,
    GRAD_LOGP_PTR,
    stride_m,
    V: tl.constexpr,
    MULT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    INV_SOFTCAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    raw_row = RAW_PTR + row * stride_m
    tgt = tl.load(TGT_PTR + row)
    lse = tl.load(LSE_PTR + row)
    g = tl.load(GRAD_LOGP_PTR + row).to(tl.float32)
    LOG2E: tl.constexpr = 1.4426950408889634
    scale = MULT * INV_SOFTCAP * (-2.0 * LOG2E)

    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(raw_row + cols, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        e = tl.math.exp2(ax * scale)
        t_abs = (1.0 - e) / (1.0 + e)
        th = tl.where(x >= 0.0, t_abs, -t_abs)
        z = SOFTCAP * th
        p = tl.math.exp2((z - lse) * LOG2E)
        dz = g * (tl.where(cols == tgt, 1.0, 0.0) - p)
        dx = dz * (1.0 - th * th) * MULT
        tl.store(raw_row + cols, dx.to(tl.bfloat16), mask=mask)


class _MuseSoftcapSelectiveLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_logits: torch.Tensor, targets: torch.Tensor, mult: float, softcap: float) -> torch.Tensor:
        raw_2d = raw_logits.contiguous()
        n_rows, vocab = raw_2d.shape
        targets_1d = targets.contiguous()
        logps = torch.empty((n_rows,), dtype=torch.float32, device=raw_2d.device)
        lse = torch.empty((n_rows,), dtype=torch.float32, device=raw_2d.device)
        _muse_softcap_sel_logsm_fwd_kernel[(n_rows,)](
            raw_2d,
            targets_1d,
            logps,
            lse,
            raw_2d.stride(0),
            V=vocab,
            MULT=mult,
            SOFTCAP=softcap,
            INV_SOFTCAP=1.0 / softcap,
            BLOCK_V=4096,
            num_warps=8,
        )
        ctx.save_for_backward(raw_2d, targets_1d, lse)
        ctx.mult = mult
        ctx.softcap = softcap
        return logps

    @staticmethod
    def backward(ctx, grad_logps: torch.Tensor):
        raw_2d, targets_1d, lse = ctx.saved_tensors
        n_rows, vocab = raw_2d.shape
        g = grad_logps.contiguous()
        _muse_softcap_sel_logsm_bwd_kernel[(n_rows,)](
            raw_2d,
            targets_1d,
            lse,
            g,
            raw_2d.stride(0),
            V=vocab,
            MULT=ctx.mult,
            SOFTCAP=ctx.softcap,
            INV_SOFTCAP=1.0 / ctx.softcap,
            BLOCK_V=4096,
            num_warps=8,
        )
        return raw_2d, None, None, None


def muse_softcap_selective_log_softmax(
    raw_logits: torch.Tensor, targets: torch.Tensor, mult: float, softcap: float
) -> torch.Tensor:
    """Fused ``softcap * tanh(raw_logits * mult / softcap)`` followed by selective log-softmax over ``targets``."""
    return _MuseSoftcapSelectiveLogSoftmax.apply(raw_logits, targets, float(mult), float(softcap))


# ---------------------------------------------------------------------------
# 2. Fused Triton ``x * sigmoid(gate)``
# ---------------------------------------------------------------------------
@triton.jit
def _mul_sigmoid_fwd_kernel(X_PTR, G_PTR, Y_PTR, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(X_PTR + offs, mask=mask).to(tl.float32)
    g = tl.load(G_PTR + offs, mask=mask).to(tl.float32)
    tl.store(Y_PTR + offs, (x * tl.sigmoid(g)).to(tl.bfloat16), mask=mask)


@triton.jit
def _mul_sigmoid_bwd_kernel(X_PTR, G_PTR, DY_PTR, DX_PTR, DG_PTR, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(X_PTR + offs, mask=mask).to(tl.float32)
    g = tl.load(G_PTR + offs, mask=mask).to(tl.float32)
    dy = tl.load(DY_PTR + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(g)
    dx = dy * s
    dg = dx * x * (1.0 - s)
    tl.store(DX_PTR + offs, dx.to(tl.bfloat16), mask=mask)
    tl.store(DG_PTR + offs, dg.to(tl.bfloat16), mask=mask)


class _FusedMulSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        gc = g.contiguous()
        y = torch.empty_like(xc)
        n = xc.numel()
        _mul_sigmoid_fwd_kernel[(triton.cdiv(n, 1024),)](xc, gc, y, n, BLOCK=1024)
        ctx.save_for_backward(xc, gc)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        xc, gc = ctx.saved_tensors
        dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        dg = torch.empty_like(gc)
        n = xc.numel()
        _mul_sigmoid_bwd_kernel[(triton.cdiv(n, 1024),)](xc, gc, dyc, dx, dg, n, BLOCK=1024)
        return dx, dg


def fused_mul_sigmoid(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and x.dtype == torch.bfloat16 and g.dtype == torch.bfloat16:
        return _FusedMulSigmoid.apply(x, g)
    return x * torch.sigmoid(g)
