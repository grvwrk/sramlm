"""Fused Triton Rotary Position Embedding (RoPE) kernel for Q and K."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_qk_kernel(
    Q_ptr,
    K_ptr,
    Cos_ptr,
    Sin_ptr,
    OutQ_ptr,
    OutK_ptr,
    stride_q_b,
    stride_q_h,
    stride_q_t,
    stride_k_b,
    stride_k_h,
    stride_k_t,
    stride_oq_b,
    stride_oq_h,
    stride_oq_t,
    stride_ok_b,
    stride_ok_h,
    stride_ok_t,
    stride_cs_b,
    stride_cs_t,
    T,
    H_q,
    H_k,
    HALF_D,
    sin_sign,
    BLOCK_D: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    bt = tl.program_id(0)
    head = tl.program_id(1)
    b = bt // T
    t = bt % T

    acc_dtype = tl.float64 if USE_FP64 else tl.float32
    cols = tl.arange(0, BLOCK_D)
    mask = cols < HALF_D

    cs_offset = b * stride_cs_b + t * stride_cs_t
    cos = tl.load(Cos_ptr + cs_offset + cols, mask=mask, other=0.0).to(acc_dtype)
    sin = tl.load(Sin_ptr + cs_offset + cols, mask=mask, other=0.0).to(acc_dtype) * sin_sign

    if head < H_q:
        q_base = b * stride_q_b + head * stride_q_h + t * stride_q_t
        oq_base = b * stride_oq_b + head * stride_oq_h + t * stride_oq_t
        q0 = tl.load(Q_ptr + q_base + cols, mask=mask, other=0.0).to(acc_dtype)
        q1 = tl.load(Q_ptr + q_base + HALF_D + cols, mask=mask, other=0.0).to(acc_dtype)
        rq0 = q0 * cos - q1 * sin
        rq1 = q1 * cos + q0 * sin
        tl.store(OutQ_ptr + oq_base + cols, rq0.to(OutQ_ptr.dtype.element_ty), mask=mask)
        tl.store(OutQ_ptr + oq_base + HALF_D + cols, rq1.to(OutQ_ptr.dtype.element_ty), mask=mask)
    else:
        k_head = head - H_q
        k_base = b * stride_k_b + k_head * stride_k_h + t * stride_k_t
        ok_base = b * stride_ok_b + k_head * stride_ok_h + t * stride_ok_t
        k0 = tl.load(K_ptr + k_base + cols, mask=mask, other=0.0).to(acc_dtype)
        k1 = tl.load(K_ptr + k_base + HALF_D + cols, mask=mask, other=0.0).to(acc_dtype)
        rk0 = k0 * cos - k1 * sin
        rk1 = k1 * cos + k0 * sin
        tl.store(OutK_ptr + ok_base + cols, rk0.to(OutK_ptr.dtype.element_ty), mask=mask)
        tl.store(OutK_ptr + ok_base + HALF_D + cols, rk1.to(OutK_ptr.dtype.element_ty), mask=mask)


def _normalize_cos_sin(cos: torch.Tensor, sin: torch.Tensor, B: int, T: int, D: int) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.shape != sin.shape:
        raise ValueError(f"cos and sin shapes must match, got {tuple(cos.shape)} vs {tuple(sin.shape)}")
    half_d = D // 2
    if cos.shape[-1] not in (D, half_d):
        raise ValueError(f"Expected cos last dim {D} or {half_d}, got {cos.shape[-1]}")

    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    elif cos.ndim == 4:
        if cos.shape[1] != 1:
            raise ValueError(f"Expected 4D cos dim 1 to be 1, got {tuple(cos.shape)}")
        cos = cos.squeeze(1)
        sin = sin.squeeze(1)
    elif cos.ndim != 3:
        raise ValueError(f"Expected 2D, 3D, or 4D cos/sin, got {cos.ndim}D")

    if cos.shape[0] not in (1, B) or cos.shape[1] < T:
        raise ValueError(f"Incompatible cos/sin shape {tuple(cos.shape)} for (B={B}, T={T})")

    cos = cos[:, :T, :half_d].contiguous()
    sin = sin[:, :T, :half_d].contiguous()
    return cos, sin


def _launch_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    sin_sign: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H_q, T, D = q.shape
    _, H_k, _, _ = k.shape
    half_d = D // 2

    q_c = q.contiguous()
    k_c = k.contiguous()
    out_q = torch.empty_like(q_c)
    out_k = torch.empty_like(k_c)

    use_fp64 = q.dtype == torch.float64 or k.dtype == torch.float64 or cos.dtype == torch.float64
    block_d = max(triton.next_power_of_2(half_d), 16)
    num_warps = 4 if block_d <= 256 else 8

    stride_cs_b = cos.stride(0) if cos.shape[0] > 1 else 0
    stride_cs_t = cos.stride(1)

    _rope_qk_kernel[(B * T, H_q + H_k)](
        q_c,
        k_c,
        cos,
        sin,
        out_q,
        out_k,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        out_q.stride(0),
        out_q.stride(1),
        out_q.stride(2),
        out_k.stride(0),
        out_k.stride(1),
        out_k.stride(2),
        stride_cs_b,
        stride_cs_t,
        T,
        H_q,
        H_k,
        half_d,
        sin_sign,
        BLOCK_D=block_d,
        USE_FP64=use_fp64,
        num_warps=num_warps,
    )
    return out_q, out_k


class _FusedRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.ndim != 4 or k.ndim != 4:
            raise ValueError(f"Expected 4D tensors (B, H, T, D), got q={tuple(q.shape)}, k={tuple(k.shape)}")
        if q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2] or q.shape[3] != k.shape[3]:
            raise ValueError(f"Mismatched B/T/D between q={tuple(q.shape)} and k={tuple(k.shape)}")
        if q.shape[-1] % 2 != 0:
            raise ValueError(f"Head dimension D must be even, got {q.shape[-1]}")

        B, _, T, D = q.shape
        cos_n, sin_n = _normalize_cos_sin(cos, sin, B, T, D)
        out_q, out_k = _launch_rope(q, k, cos_n, sin_n, sin_sign=1.0)
        ctx.save_for_backward(cos_n, sin_n)
        return out_q, out_k

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos_n, sin_n = ctx.saved_tensors
        grad_q, grad_k = _launch_rope(dq, dk, cos_n, sin_n, sin_sign=-1.0)
        return grad_q, grad_k, None, None


def fused_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Llama-style rotate-half RoPE to Q and K in a single fused Triton kernel.

    Args:
        q: Query tensor of shape ``(B, H_q, T, D)``.
        k: Key tensor of shape ``(B, H_kv, T, D)``.
        cos: Cosine frequencies of shape ``(T, D)``, ``(B, T, D)``, ``(1, 1, T, D)``, or half-D equivalents.
        sin: Sine frequencies matching ``cos`` shape.
    """
    return _FusedRoPEFn.apply(q, k, cos, sin)
