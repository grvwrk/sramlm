"""Fused Triton SwiGLU activation kernel (silu(gate) * up)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_fwd_kernel(
    Gate_ptr,
    Up_ptr,
    Out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    acc_dtype = tl.float64 if USE_FP64 else tl.float32

    a = tl.load(Gate_ptr + offsets, mask=mask, other=0.0).to(acc_dtype)
    b = tl.load(Up_ptr + offsets, mask=mask, other=0.0).to(acc_dtype)
    sig = 1.0 / (1.0 + tl.exp(-a))
    out = (a * sig) * b
    tl.store(Out_ptr + offsets, out.to(Out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(
    dOut_ptr,
    Gate_ptr,
    Up_ptr,
    dGate_ptr,
    dUp_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    acc_dtype = tl.float64 if USE_FP64 else tl.float32

    dout = tl.load(dOut_ptr + offsets, mask=mask, other=0.0).to(acc_dtype)
    a = tl.load(Gate_ptr + offsets, mask=mask, other=0.0).to(acc_dtype)
    b = tl.load(Up_ptr + offsets, mask=mask, other=0.0).to(acc_dtype)

    sig = 1.0 / (1.0 + tl.exp(-a))
    silu_a = a * sig
    db = dout * silu_a
    da = dout * b * (sig + silu_a * (1.0 - sig))

    tl.store(dGate_ptr + offsets, da.to(dGate_ptr.dtype.element_ty), mask=mask)
    tl.store(dUp_ptr + offsets, db.to(dUp_ptr.dtype.element_ty), mask=mask)


class _FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.shape != up.shape:
            raise ValueError(f"gate and up shapes must match, got {tuple(gate.shape)} vs {tuple(up.shape)}")
        gate_c = gate.contiguous()
        up_c = up.contiguous()
        out = torch.empty_like(gate_c)
        n_elements = gate_c.numel()
        use_fp64 = gate.dtype == torch.float64 or up.dtype == torch.float64

        if n_elements > 0:
            block_size = 1024
            grid = (triton.cdiv(n_elements, block_size),)
            _swiglu_fwd_kernel[grid](
                gate_c,
                up_c,
                out,
                n_elements,
                BLOCK_SIZE=block_size,
                USE_FP64=use_fp64,
                num_warps=4,
            )

        ctx.save_for_backward(gate_c, up_c)
        ctx.use_fp64 = use_fp64
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        gate_c, up_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        dgate = torch.empty_like(gate_c)
        dup = torch.empty_like(up_c)
        n_elements = gate_c.numel()

        if n_elements > 0:
            block_size = 1024
            grid = (triton.cdiv(n_elements, block_size),)
            _swiglu_bwd_kernel[grid](
                dout_c,
                gate_c,
                up_c,
                dgate,
                dup,
                n_elements,
                BLOCK_SIZE=block_size,
                USE_FP64=ctx.use_fp64,
                num_warps=4,
            )

        return dgate, dup


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * up`` in a single fused Triton kernel."""
    return _FusedSwiGLUFn.apply(gate, up)
