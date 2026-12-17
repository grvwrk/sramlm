"""Fused Triton RMSNorm kernel with custom torch.autograd.Function."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fwd_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    Rstd_ptr,
    stride_x_row,
    stride_y_row,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    X_row = X_ptr + row * stride_x_row
    Y_row = Y_ptr + row * stride_y_row
    acc_dtype = tl.float64 if USE_FP64 else tl.float32

    sum_sq = tl.full((), 0.0, dtype=acc_dtype)
    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_row + cols, mask=mask, other=0.0).to(acc_dtype)
        sum_sq += tl.sum(x * x, axis=0)

    mean_sq = sum_sq / N
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(Rstd_ptr + row, rstd)

    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_row + cols, mask=mask, other=0.0).to(acc_dtype)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(acc_dtype)
        y = (x * rstd) * w
        tl.store(Y_row + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_bwd_kernel(
    dY_ptr,
    X_ptr,
    W_ptr,
    Rstd_ptr,
    dX_ptr,
    Partial_dW_ptr,
    stride_dy_row,
    stride_x_row,
    stride_dx_row,
    stride_dw_row,
    M,
    N,
    rows_per_prog,
    BLOCK_N: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, M)
    acc_dtype = tl.float64 if USE_FP64 else tl.float32

    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(acc_dtype)
        dw_acc = tl.zeros([BLOCK_N], dtype=acc_dtype)

        for row in range(row_start, row_end):
            dy = tl.load(dY_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(acc_dtype)
            x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(acc_dtype)
            rstd = tl.load(Rstd_ptr + row).to(acc_dtype)

            x_hat = x * rstd
            dy_w = dy * w
            dw_acc += dy * x_hat

            if N <= BLOCK_N:
                dot = tl.sum(dy_w * x_hat, axis=0) / N
                dx = rstd * (dy_w - x_hat * dot)
                tl.store(dX_ptr + row * stride_dx_row + cols, dx.to(dX_ptr.dtype.element_ty), mask=mask)

        tl.store(Partial_dW_ptr + pid * stride_dw_row + cols, dw_acc, mask=mask)


@triton.jit
def _rmsnorm_bwd_dx_wide_kernel(
    dY_ptr,
    X_ptr,
    W_ptr,
    Rstd_ptr,
    dX_ptr,
    stride_dy_row,
    stride_x_row,
    stride_dx_row,
    N,
    BLOCK_N: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    acc_dtype = tl.float64 if USE_FP64 else tl.float32
    rstd = tl.load(Rstd_ptr + row).to(acc_dtype)

    dot_sum = tl.full((), 0.0, dtype=acc_dtype)
    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        dy = tl.load(dY_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(acc_dtype)
        x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(acc_dtype)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(acc_dtype)
        dot_sum += tl.sum(dy * w * (x * rstd), axis=0)

    dot = dot_sum / N
    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        dy = tl.load(dY_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(acc_dtype)
        x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(acc_dtype)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(acc_dtype)
        dx = rstd * (dy * w - (x * rstd) * dot)
        tl.store(dX_ptr + row * stride_dx_row + cols, dx.to(dX_ptr.dtype.element_ty), mask=mask)


def _select_block_n(N: int) -> tuple[int, int]:
    block_n = min(triton.next_power_of_2(N), 8192)
    block_n = max(block_n, 128)
    if block_n >= 4096:
        num_warps = 16
    elif block_n >= 1024:
        num_warps = 8
    else:
        num_warps = 4
    return block_n, num_warps


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
            raise ValueError(f"Expected weight shape ({x.shape[-1]},), got {tuple(weight.shape)}")
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        w = weight.contiguous()
        M, N = x_2d.shape
        use_fp64 = x.dtype == torch.float64 or w.dtype == torch.float64
        acc_dtype = torch.float64 if use_fp64 else torch.float32

        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=acc_dtype)
        block_n, num_warps = _select_block_n(N)

        _rmsnorm_fwd_kernel[(M,)](
            x_2d,
            w,
            y_2d,
            rstd,
            x_2d.stride(0),
            y_2d.stride(0),
            N,
            eps,
            BLOCK_N=block_n,
            USE_FP64=use_fp64,
            num_warps=num_warps,
        )

        ctx.save_for_backward(x_2d, w, rstd)
        ctx.orig_shape = x.shape
        ctx.use_fp64 = use_fp64
        return y_2d.reshape(x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        use_fp64 = ctx.use_fp64
        acc_dtype = torch.float64 if use_fp64 else torch.float32
        dy_2d = dy.reshape(-1, x_2d.shape[-1]).contiguous()
        M, N = x_2d.shape

        dx_2d = torch.empty_like(x_2d)
        block_n, num_warps = _select_block_n(N)

        num_progs = min(M, 128) if M > 0 else 1
        rows_per_prog = (M + num_progs - 1) // num_progs
        partial_dw = torch.empty((num_progs, N), device=x_2d.device, dtype=acc_dtype)

        _rmsnorm_bwd_kernel[(num_progs,)](
            dy_2d,
            x_2d,
            w,
            rstd,
            dx_2d,
            partial_dw,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx_2d.stride(0),
            partial_dw.stride(0),
            M,
            N,
            rows_per_prog,
            BLOCK_N=block_n,
            USE_FP64=use_fp64,
            num_warps=num_warps,
        )

        if N > block_n:
            _rmsnorm_bwd_dx_wide_kernel[(M,)](
                dy_2d,
                x_2d,
                w,
                rstd,
                dx_2d,
                dy_2d.stride(0),
                x_2d.stride(0),
                dx_2d.stride(0),
                N,
                BLOCK_N=block_n,
                USE_FP64=use_fp64,
                num_warps=num_warps,
            )

        dw = partial_dw.sum(dim=0).to(w.dtype)
        return dx_2d.reshape(ctx.orig_shape), dw, None


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply RMSNorm using a fused Triton kernel.

    Args:
        x: Input tensor of shape ``(..., N)``.
        weight: Scale parameter of shape ``(N,)``.
        eps: Numerical stability constant added before ``rsqrt``.
    """
    return _FusedRMSNormFn.apply(x, weight, eps)
