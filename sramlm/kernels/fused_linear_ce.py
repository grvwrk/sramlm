"""SRAM-tiled Fused Linear Cross-Entropy in Triton.

Computes ``cross_entropy(x @ weight.T + bias, targets)`` without ever
materializing the ``[B*T, V]`` logit matrix in HBM.

Forward uses vocab-tiled online softmax with Tensor Core ``tl.dot`` and saves
only the per-token ``logsumexp`` vector ``LSE`` of shape ``(N,)`` for backward.
Backward recomputes logit tiles in SRAM from ``(x, weight, LSE)`` to produce
``dx``, ``dweight``, and optional ``dbias`` without materializing logits in HBM.
"""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_ce_fwd_kernel(
    X_ptr,
    W_ptr,
    Bias_ptr,
    Targets_ptr,
    LSE_ptr,
    Loss_ptr,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    N,
    V,
    H,
    ignore_index,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FP64: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N

    acc_dtype = tl.float64 if USE_FP64 else tl.float32
    targets = tl.load(Targets_ptr + offs_m, mask=mask_m, other=ignore_index)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=acc_dtype)
    d_i = tl.zeros([BLOCK_M], dtype=acc_dtype)
    target_logit = tl.zeros([BLOCK_M], dtype=acc_dtype)

    for v_start in range(0, V, BLOCK_N):
        offs_n = v_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < V

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=acc_dtype)
        if USE_FP64:
            for k in range(0, H):
                xk = tl.load(X_ptr + offs_m * stride_xm + k * stride_xk, mask=mask_m, other=0.0).to(tl.float64)
                wk = tl.load(W_ptr + offs_n * stride_wn + k * stride_wk, mask=mask_n, other=0.0).to(tl.float64)
                acc += xk[:, None] * wk[None, :]
        else:
            for k_start in range(0, H, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                mask_k = offs_k < H
                x_tile = tl.load(
                    X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision=INPUT_PRECISION)

        if HAS_BIAS:
            b = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(acc_dtype)
            acc += b[None, :]

        logits_masked = tl.where(mask_n[None, :], acc, -float("inf"))
        m_ij = tl.max(logits_masked, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(logits_masked - m_new[:, None]), axis=1)
        m_i = m_new

        is_target = mask_n[None, :] & (offs_n[None, :] == targets[:, None])
        target_logit += tl.sum(tl.where(is_target, acc, 0.0), axis=1)

    lse = m_i + tl.log(d_i)
    valid = mask_m & (targets != ignore_index) & (targets >= 0) & (targets < V)
    loss = tl.where(valid, lse - target_logit, 0.0)

    tl.store(LSE_ptr + offs_m, lse, mask=mask_m)
    tl.store(Loss_ptr + offs_m, loss, mask=mask_m)


@triton.jit
def _fused_linear_ce_bwd_dx_kernel(
    X_ptr,
    W_ptr,
    Bias_ptr,
    Targets_ptr,
    LSE_ptr,
    Scale_ptr,
    dX_ptr,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_dxm,
    stride_dxk,
    N,
    V,
    H,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FP64: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N

    acc_dtype = tl.float64 if USE_FP64 else tl.float32
    targets = tl.load(Targets_ptr + offs_m, mask=mask_m, other=-1)
    lse = tl.load(LSE_ptr + offs_m, mask=mask_m, other=0.0).to(acc_dtype)
    scale = tl.load(Scale_ptr + offs_m, mask=mask_m, other=0.0).to(acc_dtype)

    for v_start in range(0, V, BLOCK_N):
        offs_n = v_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < V

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=acc_dtype)
        if USE_FP64:
            for k in range(0, H):
                xk = tl.load(X_ptr + offs_m * stride_xm + k * stride_xk, mask=mask_m, other=0.0).to(tl.float64)
                wk = tl.load(W_ptr + offs_n * stride_wn + k * stride_wk, mask=mask_n, other=0.0).to(tl.float64)
                acc += xk[:, None] * wk[None, :]
        else:
            for k_start in range(0, H, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                mask_k = offs_k < H
                x_tile = tl.load(
                    X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision=INPUT_PRECISION)

        if HAS_BIAS:
            b = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(acc_dtype)
            acc += b[None, :]

        p = tl.exp(acc - lse[:, None])
        is_target = mask_n[None, :] & (offs_n[None, :] == targets[:, None])
        dz = scale[:, None] * (p - tl.where(is_target, 1.0, 0.0))
        dz = tl.where(mask_m[:, None] & mask_n[None, :], dz, 0.0)

        if USE_FP64:
            for k in range(0, H):
                wk = tl.load(W_ptr + offs_n * stride_wn + k * stride_wk, mask=mask_n, other=0.0).to(tl.float64)
                dx_k = tl.sum(dz * wk[None, :], axis=1)
                ptr = dX_ptr + offs_m * stride_dxm + k * stride_dxk
                if v_start > 0:
                    dx_k += tl.load(ptr, mask=mask_m, other=0.0).to(tl.float64)
                tl.store(ptr, dx_k, mask=mask_m)
        else:
            dz_cast = dz.to(W_ptr.dtype.element_ty)
            for k_start in range(0, H, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                mask_k = offs_k < H
                w_tile = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                ptr = dX_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :] * stride_dxk
                if v_start == 0:
                    dx_tile = tl.dot(dz_cast, w_tile, input_precision=INPUT_PRECISION)
                else:
                    prev = tl.load(ptr, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                    dx_tile = tl.dot(dz_cast, w_tile, acc=prev, input_precision=INPUT_PRECISION)
                tl.store(ptr, dx_tile, mask=mask_m[:, None] & mask_k[None, :])


@triton.jit
def _fused_linear_ce_bwd_dw_kernel(
    X_ptr,
    W_ptr,
    Bias_ptr,
    Targets_ptr,
    LSE_ptr,
    Scale_ptr,
    dW_ptr,
    dBias_ptr,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_dwn,
    stride_dwk,
    N,
    V,
    H,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FP64: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < V

    acc_dtype = tl.float64 if USE_FP64 else tl.float32
    if HAS_BIAS:
        b = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(acc_dtype)
        dbias_acc = tl.zeros([BLOCK_N], dtype=acc_dtype)

    for m_start in range(0, N, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < N

        targets = tl.load(Targets_ptr + offs_m, mask=mask_m, other=-1)
        lse = tl.load(LSE_ptr + offs_m, mask=mask_m, other=0.0).to(acc_dtype)
        scale = tl.load(Scale_ptr + offs_m, mask=mask_m, other=0.0).to(acc_dtype)

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=acc_dtype)
        if USE_FP64:
            for k in range(0, H):
                xk = tl.load(X_ptr + offs_m * stride_xm + k * stride_xk, mask=mask_m, other=0.0).to(tl.float64)
                wk = tl.load(W_ptr + offs_n * stride_wn + k * stride_wk, mask=mask_n, other=0.0).to(tl.float64)
                acc += xk[:, None] * wk[None, :]
        else:
            for k_start in range(0, H, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                mask_k = offs_k < H
                x_tile = tl.load(
                    X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision=INPUT_PRECISION)

        if HAS_BIAS:
            acc += b[None, :]

        p = tl.exp(acc - lse[:, None])
        is_target = mask_n[None, :] & (offs_n[None, :] == targets[:, None])
        dz = scale[:, None] * (p - tl.where(is_target, 1.0, 0.0))
        dz = tl.where(mask_m[:, None] & mask_n[None, :], dz, 0.0)

        if HAS_BIAS:
            dbias_acc += tl.sum(dz, axis=0)

        if USE_FP64:
            for k in range(0, H):
                xk = tl.load(X_ptr + offs_m * stride_xm + k * stride_xk, mask=mask_m, other=0.0).to(tl.float64)
                dw_k = tl.sum(dz * xk[:, None], axis=0)
                ptr = dW_ptr + offs_n * stride_dwn + k * stride_dwk
                if m_start > 0:
                    dw_k += tl.load(ptr, mask=mask_n, other=0.0).to(tl.float64)
                tl.store(ptr, dw_k, mask=mask_n)
        else:
            dz_t = tl.trans(dz.to(X_ptr.dtype.element_ty))
            for k_start in range(0, H, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                mask_k = offs_k < H
                x_tile = tl.load(
                    X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                ptr = dW_ptr + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk
                if m_start == 0:
                    dw_tile = tl.dot(dz_t, x_tile, input_precision=INPUT_PRECISION)
                else:
                    prev = tl.load(ptr, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                    dw_tile = tl.dot(dz_t, x_tile, acc=prev, input_precision=INPUT_PRECISION)
                tl.store(ptr, dw_tile, mask=mask_n[:, None] & mask_k[None, :])

    if HAS_BIAS:
        tl.store(dBias_ptr + offs_n, dbias_acc.to(dBias_ptr.dtype.element_ty), mask=mask_n)


def _select_tile_config(
    N: int, V: int, H: int, use_fp64: bool, role: Literal["fwd", "dx", "dw"]
) -> tuple[int, int, int, int, int]:
    if use_fp64:
        return 16, 16, 16, 4, 2
    block_k = 32 if H >= 32 else 16
    if role == "dw":
        block_m = 128 if N >= 128 else (64 if N >= 64 else 32)
        block_n = 64
    else:
        block_m = 64 if N >= 64 else 32
        block_n = 128 if V >= 128 else 64
    return block_m, block_n, block_k, 4, 3


class _FusedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        ignore_index: int,
        reduction: Literal["mean", "sum", "none"],
    ) -> torch.Tensor:
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight (V, H), got {tuple(weight.shape)}")
        V, H = weight.shape
        if x.shape[-1] != H:
            raise ValueError(f"Input last dim {x.shape[-1]} does not match weight in_features {H}")
        if bias is not None and bias.shape != (V,):
            raise ValueError(f"Expected bias shape ({V},), got {tuple(bias.shape)}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")

        orig_target_shape = targets.shape
        x_2d = x.reshape(-1, H).contiguous()
        w_c = weight.contiguous()
        targets_1d = targets.reshape(-1).contiguous()
        if x_2d.shape[0] != targets_1d.shape[0]:
            raise ValueError(f"Batch*seq mismatch: x has {x_2d.shape[0]} rows, targets has {targets_1d.shape[0]}")

        bias_c = bias.contiguous() if bias is not None else None
        N = x_2d.shape[0]
        use_fp64 = x.dtype == torch.float64 or weight.dtype == torch.float64
        acc_dtype = torch.float64 if use_fp64 else torch.float32
        input_precision = "ieee" if x_2d.dtype == torch.float32 else "tf32"

        lse = torch.empty((N,), device=x.device, dtype=acc_dtype)
        losses = torch.empty((N,), device=x.device, dtype=acc_dtype)

        block_m, block_n, block_k, num_warps, num_stages = _select_tile_config(N, V, H, use_fp64, "fwd")
        dummy_bias = x_2d

        if N > 0:
            _fused_linear_ce_fwd_kernel[(triton.cdiv(N, block_m),)](
                x_2d,
                w_c,
                bias_c if bias_c is not None else dummy_bias,
                targets_1d,
                lse,
                losses,
                x_2d.stride(0),
                x_2d.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                N,
                V,
                H,
                ignore_index,
                HAS_BIAS=bias_c is not None,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                USE_FP64=use_fp64,
                INPUT_PRECISION=input_precision,
                num_warps=num_warps,
                num_stages=num_stages,
            )

        valid_mask = targets_1d != ignore_index
        valid_count = valid_mask.sum()

        ctx.save_for_backward(x_2d, w_c, bias_c, targets_1d, lse, valid_count)
        ctx.orig_x_shape = x.shape
        ctx.orig_target_shape = orig_target_shape
        ctx.ignore_index = ignore_index
        ctx.reduction = reduction
        ctx.use_fp64 = use_fp64
        ctx.input_precision = input_precision

        if reduction == "none":
            return losses.to(x.dtype).reshape(orig_target_shape)
        if reduction == "sum":
            return losses.sum().to(x.dtype)
        # mean
        denom = valid_count.to(acc_dtype).clamp(min=1.0)
        out = losses.sum() / denom
        if valid_count.item() == 0:
            out = out * 0.0
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_c, bias_c, targets_1d, lse, valid_count = ctx.saved_tensors
        N, H = x_2d.shape
        V = w_c.shape[0]
        use_fp64 = ctx.use_fp64
        acc_dtype = torch.float64 if use_fp64 else torch.float32

        valid_mask = (targets_1d != ctx.ignore_index) & (targets_1d >= 0) & (targets_1d < V)
        if ctx.reduction == "none":
            scale = grad_output.reshape(-1).to(acc_dtype)
            scale = torch.where(valid_mask, scale, torch.zeros_like(scale))
        elif ctx.reduction == "sum":
            scale = torch.where(
                valid_mask,
                grad_output.to(acc_dtype).expand(N),
                torch.zeros((N,), device=x_2d.device, dtype=acc_dtype),
            )
        else:
            denom = valid_count.to(acc_dtype).clamp(min=1.0)
            s = (grad_output.to(acc_dtype) / denom) if valid_count.item() > 0 else torch.zeros((), device=x_2d.device, dtype=acc_dtype)
            scale = torch.where(valid_mask, s.expand(N), torch.zeros((N,), device=x_2d.device, dtype=acc_dtype))

        dx_acc = torch.empty((N, H), device=x_2d.device, dtype=acc_dtype)
        dw_acc = torch.empty((V, H), device=w_c.device, dtype=acc_dtype)
        has_bias = bias_c is not None
        dbias = torch.empty((V,), device=w_c.device, dtype=bias_c.dtype) if has_bias else None
        dummy = x_2d

        dx_bm, dx_bn, dx_bk, dx_nw, dx_ns = _select_tile_config(N, V, H, use_fp64, "dx")
        dw_bm, dw_bn, dw_bk, dw_nw, dw_ns = _select_tile_config(N, V, H, use_fp64, "dw")

        if N > 0:
            _fused_linear_ce_bwd_dx_kernel[(triton.cdiv(N, dx_bm),)](
                x_2d,
                w_c,
                bias_c if has_bias else dummy,
                targets_1d,
                lse,
                scale,
                dx_acc,
                x_2d.stride(0),
                x_2d.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                dx_acc.stride(0),
                dx_acc.stride(1),
                N,
                V,
                H,
                HAS_BIAS=has_bias,
                BLOCK_M=dx_bm,
                BLOCK_N=dx_bn,
                BLOCK_K=dx_bk,
                USE_FP64=use_fp64,
                INPUT_PRECISION=ctx.input_precision,
                num_warps=dx_nw,
                num_stages=dx_ns,
            )

            _fused_linear_ce_bwd_dw_kernel[(triton.cdiv(V, dw_bn),)](
                x_2d,
                w_c,
                bias_c if has_bias else dummy,
                targets_1d,
                lse,
                scale,
                dw_acc,
                dbias if has_bias else dummy,
                x_2d.stride(0),
                x_2d.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                dw_acc.stride(0),
                dw_acc.stride(1),
                N,
                V,
                H,
                HAS_BIAS=has_bias,
                BLOCK_M=dw_bm,
                BLOCK_N=dw_bn,
                BLOCK_K=dw_bk,
                USE_FP64=use_fp64,
                INPUT_PRECISION=ctx.input_precision,
                num_warps=dw_nw,
                num_stages=dw_ns,
            )
        else:
            dx_acc.zero_()
            dw_acc.zero_()
            if has_bias:
                dbias.zero_()

        dx = dx_acc.to(x_2d.dtype).reshape(ctx.orig_x_shape)
        dw = dw_acc.to(w_c.dtype)
        return dx, dw, None, dbias, None, None


def fused_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Compute linear projection + cross-entropy loss without materializing logits in HBM.

    Args:
        x: Hidden states of shape ``(..., H)``.
        weight: Vocabulary projection weights of shape ``(V, H)``.
        targets: Ground-truth token indices of shape ``(...)``.
        bias: Optional bias of shape ``(V,)``.
        ignore_index: Target index to mask out from loss and gradients.
        reduction: ``"mean"``, ``"sum"``, or ``"none"``.
    """
    return _FusedLinearCrossEntropyFn.apply(x, weight, targets, bias, ignore_index, reduction)
