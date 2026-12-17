import pytest
import torch
import torch.nn.functional as F

from sramlm.kernels.fused_linear_ce import fused_linear_cross_entropy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_linear_ce(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    x_f = x.float() if x.dtype != torch.float64 else x
    w_f = weight.float() if weight.dtype != torch.float64 else weight
    b_f = (bias.float() if bias.dtype != torch.float64 else bias) if bias is not None else None
    logits = F.linear(x_f.reshape(-1, x.shape[-1]), w_f, b_f)
    loss = F.cross_entropy(logits, targets.reshape(-1), ignore_index=ignore_index, reduction=reduction)
    if reduction == "none":
        loss = loss.reshape(targets.shape)
    return loss.to(x.dtype)


@pytest.mark.parametrize("N,H,V", [(16, 64, 128), (37, 96, 300), (128, 256, 2049)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_fused_linear_ce_parity(N, H, V, dtype, has_bias, reduction):
    torch.manual_seed(42)
    x = torch.randn(N, H, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(V, H, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(V, device="cuda", dtype=dtype, requires_grad=True) if has_bias else None

    targets = torch.randint(0, V, (N,), device="cuda", dtype=torch.long)
    targets[::7] = -100

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True) if has_bias else None

    loss = fused_linear_cross_entropy(x, w, targets, bias=b, ignore_index=-100, reduction=reduction)
    loss_ref = _ref_linear_ce(x_ref, w_ref, targets, bias=b_ref, ignore_index=-100, reduction=reduction)

    atol = 1e-4 if dtype == torch.float32 else 5e-2
    rtol = 1e-4 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)

    if reduction == "none":
        grad_out = torch.randn_like(loss)
        loss.backward(grad_out)
        loss_ref.backward(grad_out)
    else:
        loss.backward()
        loss_ref.backward()

    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=atol, rtol=rtol)
    if has_bias:
        torch.testing.assert_close(b.grad, b_ref.grad, atol=atol, rtol=rtol)


def test_fused_linear_ce_3d_and_all_ignored():
    torch.manual_seed(7)
    B, T, H, V = 2, 17, 128, 513
    x = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.full((B, T), -100, device="cuda", dtype=torch.long)

    loss = fused_linear_cross_entropy(x, w, targets, ignore_index=-100, reduction="mean")
    assert loss.item() == 0.0
    loss.backward()
    assert torch.all(x.grad == 0)
    assert torch.all(w.grad == 0)


def test_fused_linear_ce_gradcheck():
    torch.manual_seed(99)
    x = torch.randn(5, 11, device="cuda", dtype=torch.float64, requires_grad=True)
    w = torch.randn(19, 11, device="cuda", dtype=torch.float64, requires_grad=True)
    b = torch.randn(19, device="cuda", dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 7, -100, 18, 3], device="cuda", dtype=torch.long)

    assert torch.autograd.gradcheck(
        lambda a, wt, bs: fused_linear_cross_entropy(a, wt, targets, bias=bs, ignore_index=-100, reduction="mean"),
        (x, w, b),
        eps=1e-6,
        atol=1e-4,
    )


def test_fused_linear_ce_no_logit_hbm_materialization():
    """Verify peak extra memory during forward is O(B*T), not O(B*T*V)."""
    torch.manual_seed(0)
    N, H, V = 1024, 256, 65536
    x = torch.randn(N, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, V, (N,), device="cuda", dtype=torch.long)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    loss = fused_linear_cross_entropy(x, w, targets)
    peak_extra = torch.cuda.max_memory_allocated() - mem_before

    # Full [1024, 65536] bf16 logits alone would be 128 MiB; fused forward uses < 1 MiB.
    assert peak_extra < 4 * 1024 * 1024, f"Unexpectedly high forward allocation: {peak_extra} bytes"
    loss.backward()
