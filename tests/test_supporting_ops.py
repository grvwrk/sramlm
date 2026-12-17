import pytest
import torch
import torch.nn.functional as F

from sramlm.kernels.rmsnorm import fused_rmsnorm
from sramlm.kernels.rope import fused_rope
from sramlm.kernels.swiglu import fused_swiglu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f = x.float() if x.dtype != torch.float64 else x
    w_f = w.float() if w.dtype != torch.float64 else w
    rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * rstd * w_f).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    q_f = q.float() if q.dtype != torch.float64 else q
    k_f = k.float() if k.dtype != torch.float64 else k
    cos_f = cos.float() if cos.dtype != torch.float64 else cos
    sin_f = sin.float() if sin.dtype != torch.float64 else sin

    if cos_f.shape[-1] == q.shape[-1] // 2:
        cos_f = torch.cat([cos_f, cos_f], dim=-1)
        sin_f = torch.cat([sin_f, sin_f], dim=-1)
    if cos_f.ndim == 2:
        cos_f = cos_f[None, None, :, :]
        sin_f = sin_f[None, None, :, :]
    elif cos_f.ndim == 3:
        cos_f = cos_f[:, None, :, :]
        sin_f = sin_f[:, None, :, :]

    T = q.shape[2]
    cos_f = cos_f[:, :, :T, :]
    sin_f = sin_f[:, :, :T, :]

    q_out = q_f * cos_f + _rotate_half(q_f) * sin_f
    k_out = k_f * cos_f + _rotate_half(k_f) * sin_f
    return q_out.to(q.dtype), k_out.to(k.dtype)


def _ref_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.float() if gate.dtype != torch.float64 else gate
    u = up.float() if up.dtype != torch.float64 else up
    return (F.silu(g) * u).to(gate.dtype)


@pytest.mark.parametrize("shape", [(4, 128), (2, 16, 768), (3, 1000), (2, 10000)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rmsnorm_parity(shape, dtype):
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(shape[-1], device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    y = fused_rmsnorm(x, w, eps=1e-6)
    y_ref = _ref_rmsnorm(x_ref, w_ref, eps=1e-6)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y, y_ref, atol=atol, rtol=rtol)

    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref.backward(dy)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=atol * 2, rtol=rtol * 2)


def test_rmsnorm_gradcheck():
    torch.manual_seed(1)
    x = torch.randn(3, 17, device="cuda", dtype=torch.float64, requires_grad=True)
    w = torch.randn(17, device="cuda", dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: fused_rmsnorm(a, b, 1e-6), (x, w), eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("B,H_q,H_k,T,D", [(2, 8, 2, 32, 64), (1, 12, 4, 17, 96)])
@pytest.mark.parametrize("cos_mode", ["2d_full", "3d_half"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rope_parity(B, H_q, H_k, T, D, cos_mode, dtype):
    torch.manual_seed(2)
    q = torch.randn(B, H_q, T, D, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(B, H_k, T, D, device="cuda", dtype=dtype, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)

    angles = torch.randn(B if cos_mode == "3d_half" else T, *( (T, D // 2) if cos_mode == "3d_half" else (D // 2,) ), device="cuda", dtype=dtype)
    if cos_mode == "2d_full":
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    else:
        cos = angles.cos()
        sin = angles.sin()

    qo, ko = fused_rope(q, k, cos, sin)
    qo_ref, ko_ref = _ref_rope(q_ref, k_ref, cos, sin)

    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-4 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(qo, qo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ko, ko_ref, atol=atol, rtol=rtol)

    dq = torch.randn_like(qo)
    dk = torch.randn_like(ko)
    torch.autograd.backward([qo, ko], [dq, dk])
    torch.autograd.backward([qo_ref, ko_ref], [dq, dk])
    torch.testing.assert_close(q.grad, q_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=atol, rtol=rtol)


def test_rope_gradcheck():
    torch.manual_seed(3)
    q = torch.randn(2, 3, 5, 12, device="cuda", dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 1, 5, 12, device="cuda", dtype=torch.float64, requires_grad=True)
    ang = torch.randn(5, 6, device="cuda", dtype=torch.float64)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
    assert torch.autograd.gradcheck(lambda a, b: fused_rope(a, b, cos, sin), (q, k), eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("shape", [(4, 256), (2, 33, 1537)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_swiglu_parity(shape, dtype):
    torch.manual_seed(4)
    g = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    u = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    g_ref = g.detach().clone().requires_grad_(True)
    u_ref = u.detach().clone().requires_grad_(True)

    y = fused_swiglu(g, u)
    y_ref = _ref_swiglu(g_ref, u_ref)

    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-4 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(y, y_ref, atol=atol, rtol=rtol)

    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref.backward(dy)
    torch.testing.assert_close(g.grad, g_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(u.grad, u_ref.grad, atol=atol, rtol=rtol)


def test_swiglu_gradcheck():
    torch.manual_seed(5)
    g = torch.randn(3, 19, device="cuda", dtype=torch.float64, requires_grad=True)
    u = torch.randn(3, 19, device="cuda", dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fused_swiglu, (g, u), eps=1e-6, atol=1e-4)
