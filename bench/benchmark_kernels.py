"""Benchmarks (triton.testing.do_bench) vs eager PyTorch & torch.compile, plus roofline analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from sramlm.kernels.fused_linear_ce import fused_linear_cross_entropy
from sramlm.kernels.rmsnorm import fused_rmsnorm
from sramlm.kernels.rope import fused_rope
from sramlm.kernels.swiglu import fused_swiglu

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
except ImportError:
    LigerFusedLinearCrossEntropyLoss = None


@dataclass
class BenchResult:
    op: str
    shape: str
    eager_ms: float | None
    compile_ms: float | None
    triton_ms: float
    speedup_vs_eager: float | None
    speedup_vs_compile: float | None
    eager_peak_mib: float | None
    compile_peak_mib: float | None
    triton_peak_mib: float
    triton_bw_gbs: float
    triton_tflops: float
    liger_ms: float | None = None
    liger_peak_mib: float | None = None
    speedup_vs_liger: float | None = None
    notes: str = ""


def _measure_peak_mib(fn, prep_fn=None) -> float | None:
    if prep_fn is not None:
        prep_fn()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        fn()
        torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    return (torch.cuda.max_memory_allocated() - base) / (1024**2)


def _safe_bench(fn) -> float | None:
    try:
        # Warmup once to catch OOM or compile errors cleanly
        fn()
        torch.cuda.synchronize()
        return float(triton.testing.do_bench(fn, warmup=25, rep=100))
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def measure_device_ceilings() -> dict:
    props = torch.cuda.get_device_properties(0)
    # Empirical HBM bandwidth via large tensor copy (2 * N * 4 bytes)
    n_elems = 64 * 1024 * 1024  # 256 MiB
    src = torch.empty(n_elems, device="cuda", dtype=torch.float32)
    dst = torch.empty(n_elems, device="cuda", dtype=torch.float32)
    copy_ms = triton.testing.do_bench(lambda: dst.copy_(src), warmup=25, rep=100)
    emp_bw_gbs = (2 * n_elems * 4) / (copy_ms * 1e-3) / 1e9
    del src, dst

    # Empirical BF16 Tensor Core TFLOPS via large GEMM
    M = N = K = 4096
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    gemm_ms = triton.testing.do_bench(lambda: torch.mm(a, b), warmup=25, rep=100)
    emp_bf16_tflops = (2 * M * N * K) / (gemm_ms * 1e-3) / 1e12
    del a, b
    torch.cuda.empty_cache()

    ridge_point = (emp_bf16_tflops * 1e12) / (emp_bw_gbs * 1e9)
    return {
        "gpu_name": props.name,
        "sm_count": props.multi_processor_count,
        "total_vram_gib": round(props.total_memory / (1024**3), 2),
        "empirical_hbm_bw_gbs": round(emp_bw_gbs, 2),
        "empirical_bf16_tflops": round(emp_bf16_tflops, 2),
        "ridge_flop_per_byte": round(ridge_point, 2),
    }


def bench_rmsnorm() -> list[BenchResult]:
    results = []
    dtype = torch.bfloat16
    for M, N in [(2048, 1024), (2048, 2048), (4096, 4096)]:
        x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.randn(N, device="cuda", dtype=dtype, requires_grad=True)
        dy = torch.randn(M, N, device="cuda", dtype=dtype)

        def eager_ref(x_in, w_in):
            xf = x_in.float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (xf * rstd * w_in.float()).to(dtype)

        compiled_ref = torch.compile(eager_ref)

        def clear_grads():
            x.grad = None
            w.grad = None

        def run_fwd_bwd(fn):
            clear_grads()
            y = fn(x, w)
            y.backward(dy)

        eager_ms = _safe_bench(lambda: run_fwd_bwd(eager_ref))
        compile_ms = _safe_bench(lambda: run_fwd_bwd(compiled_ref))
        triton_ms = _safe_bench(lambda: run_fwd_bwd(lambda a, b: fused_rmsnorm(a, b, 1e-6)))

        # Minimum algorithmic HBM bytes (fwd+bwd):
        # Fwd: read x, w; write y (all bf16=2B) + rstd (fp32)
        # Bwd: read dy, x, w; write dx, dw
        bytes_moved = 5 * M * N * 2 + 3 * N * 2 + 2 * M * 4
        flops = 8 * M * N
        bw_gbs = bytes_moved / (triton_ms * 1e-3) / 1e9
        tflops = flops / (triton_ms * 1e-3) / 1e12

        results.append(
            BenchResult(
                op="RMSNorm (fwd+bwd)",
                shape=f"({M}, {N})",
                eager_ms=round(eager_ms, 4),
                compile_ms=round(compile_ms, 4),
                triton_ms=round(triton_ms, 4),
                speedup_vs_eager=round(eager_ms / triton_ms, 2),
                speedup_vs_compile=round(compile_ms / triton_ms, 2),
                eager_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(eager_ref), clear_grads), 2),
                compile_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(compiled_ref), clear_grads), 2),
                triton_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(lambda a, b: fused_rmsnorm(a, b, 1e-6)), clear_grads), 2),
                triton_bw_gbs=round(bw_gbs, 2),
                triton_tflops=round(tflops, 4),
                notes=f"AI={flops/bytes_moved:.2f} F/B (memory-bound)",
            )
        )
    return results


def bench_rope() -> list[BenchResult]:
    results = []
    dtype = torch.bfloat16
    for B, H_q, H_k, T, D in [(4, 16, 4, 512, 64), (4, 32, 8, 512, 128)]:
        q = torch.randn(B, H_q, T, D, device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn(B, H_k, T, D, device="cuda", dtype=dtype, requires_grad=True)
        ang = torch.randn(T, D // 2, device="cuda", dtype=dtype)
        cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
        sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
        dq = torch.randn_like(q)
        dk = torch.randn_like(k)

        def eager_ref(qin, kin, c, s):
            qf, kf = qin.float(), kin.float()
            cf, sf = c.float()[None, None, :, :], s.float()[None, None, :, :]
            qh = torch.cat((-qf[..., D // 2 :], qf[..., : D // 2]), dim=-1)
            kh = torch.cat((-kf[..., D // 2 :], kf[..., : D // 2]), dim=-1)
            return (qf * cf + qh * sf).to(dtype), (kf * cf + kh * sf).to(dtype)

        compiled_ref = torch.compile(eager_ref)

        def clear_grads():
            q.grad = None
            k.grad = None

        def run_fwd_bwd(fn):
            clear_grads()
            qo, ko = fn(q, k, cos, sin)
            torch.autograd.backward([qo, ko], [dq, dk])

        eager_ms = _safe_bench(lambda: run_fwd_bwd(eager_ref))
        compile_ms = _safe_bench(lambda: run_fwd_bwd(compiled_ref))
        triton_ms = _safe_bench(lambda: run_fwd_bwd(fused_rope))

        elems = B * (H_q + H_k) * T * D
        bytes_moved = 4 * elems * 2 + 2 * T * D * 2
        flops = 6 * elems
        bw_gbs = bytes_moved / (triton_ms * 1e-3) / 1e9
        tflops = flops / (triton_ms * 1e-3) / 1e12

        results.append(
            BenchResult(
                op="RoPE Q+K (fwd+bwd)",
                shape=f"B={B},Hq={H_q},Hk={H_k},T={T},D={D}",
                eager_ms=round(eager_ms, 4),
                compile_ms=round(compile_ms, 4),
                triton_ms=round(triton_ms, 4),
                speedup_vs_eager=round(eager_ms / triton_ms, 2),
                speedup_vs_compile=round(compile_ms / triton_ms, 2),
                eager_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(eager_ref), clear_grads), 2),
                compile_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(compiled_ref), clear_grads), 2),
                triton_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(fused_rope), clear_grads), 2),
                triton_bw_gbs=round(bw_gbs, 2),
                triton_tflops=round(tflops, 4),
                notes=f"AI={flops/bytes_moved:.2f} F/B (memory-bound)",
            )
        )
    return results


def bench_swiglu() -> list[BenchResult]:
    results = []
    dtype = torch.bfloat16
    for M, N in [(2048, 2816), (2048, 5632)]:
        g = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        u = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        dy = torch.randn(M, N, device="cuda", dtype=dtype)

        def eager_ref(gin, uin):
            return (F.silu(gin.float()) * uin.float()).to(dtype)

        compiled_ref = torch.compile(eager_ref)

        def clear_grads():
            g.grad = None
            u.grad = None

        def run_fwd_bwd(fn):
            clear_grads()
            y = fn(g, u)
            y.backward(dy)

        eager_ms = _safe_bench(lambda: run_fwd_bwd(eager_ref))
        compile_ms = _safe_bench(lambda: run_fwd_bwd(compiled_ref))
        triton_ms = _safe_bench(lambda: run_fwd_bwd(fused_swiglu))

        elems = M * N
        # Fwd: read g,u + write y (3*elems*2B); Bwd: read dy,g,u + write dg,du (5*elems*2B)
        bytes_moved = 8 * elems * 2
        flops = 11 * elems
        bw_gbs = bytes_moved / (triton_ms * 1e-3) / 1e9
        tflops = flops / (triton_ms * 1e-3) / 1e12

        results.append(
            BenchResult(
                op="SwiGLU (fwd+bwd)",
                shape=f"({M}, {N})",
                eager_ms=round(eager_ms, 4),
                compile_ms=round(compile_ms, 4),
                triton_ms=round(triton_ms, 4),
                speedup_vs_eager=round(eager_ms / triton_ms, 2),
                speedup_vs_compile=round(compile_ms / triton_ms, 2),
                eager_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(eager_ref), clear_grads), 2),
                compile_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(compiled_ref), clear_grads), 2),
                triton_peak_mib=round(_measure_peak_mib(lambda: run_fwd_bwd(fused_swiglu), clear_grads), 2),
                triton_bw_gbs=round(bw_gbs, 2),
                triton_tflops=round(tflops, 4),
                notes=f"AI={flops/bytes_moved:.2f} F/B (memory-bound)",
            )
        )
    return results


def bench_fused_linear_ce() -> list[BenchResult]:
    results = []
    dtype = torch.bfloat16
    configs = [
        (1024, 1024, 32768),   # Llama-2 vocab
        (2048, 1024, 50257),   # GPT-2 vocab
        (2048, 1024, 128256),  # Llama-3 vocab
        (4096, 1024, 128256),  # Large batch x Llama-3 vocab (eager OOMs on 6GB!)
    ]
    for N, H, V in configs:
        x = torch.randn(N, H, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.randn(V, H, device="cuda", dtype=dtype, requires_grad=True)
        targets = torch.randint(0, V, (N,), device="cuda", dtype=torch.long)

        def eager_ref(xin, win, tgt):
            logits = F.linear(xin, win)
            return F.cross_entropy(logits.float(), tgt)

        compiled_ref = torch.compile(eager_ref)
        liger_fn = LigerFusedLinearCrossEntropyLoss() if LigerFusedLinearCrossEntropyLoss is not None else None

        def clear_grads():
            x.grad = None
            w.grad = None

        def run_fwd_bwd(fn):
            clear_grads()
            loss = fn(x, w, targets)
            loss.backward()

        eager_peak = _measure_peak_mib(lambda: run_fwd_bwd(eager_ref), clear_grads)
        eager_ms = _safe_bench(lambda: run_fwd_bwd(eager_ref)) if eager_peak is not None else None

        compile_peak = _measure_peak_mib(lambda: run_fwd_bwd(compiled_ref), clear_grads)
        compile_ms = _safe_bench(lambda: run_fwd_bwd(compiled_ref)) if compile_peak is not None else None

        if liger_fn is not None:
            liger_call = lambda xin, win, tgt: liger_fn(win, xin, tgt)
            liger_peak = _measure_peak_mib(lambda: run_fwd_bwd(liger_call), clear_grads)
            liger_ms = _safe_bench(lambda: run_fwd_bwd(liger_call)) if liger_peak is not None else None
        else:
            liger_peak = None
            liger_ms = None

        triton_peak = _measure_peak_mib(lambda: run_fwd_bwd(fused_linear_cross_entropy), clear_grads)
        triton_ms = _safe_bench(lambda: run_fwd_bwd(fused_linear_cross_entropy))

        # Algorithmic FLOPs (fwd GEMM + bwd dX GEMM + bwd dW GEMM, plus recomputed fwd GEMM in bwd_dx + bwd_dw)
        # Standard linear+CE has 3 GEMMs (6*N*V*H).
        # Our zero-atomic recomputed fused kernel does 5 GEMMs (fwd + bwd_dx recompute + bwd_dx + bwd_dw recompute + bwd_dw) = 10*N*V*H.
        # Minimum algorithmic bytes for zero-logit HBM materialization (read X, W; write dX, dW):
        min_bytes = (N * H + V * H) * 2 * 2  # ~2 passes of (X + W)
        std_flops = 6 * N * V * H
        tflops = std_flops / (triton_ms * 1e-3) / 1e12
        bw_gbs = min_bytes / (triton_ms * 1e-3) / 1e9

        results.append(
            BenchResult(
                op="Linear+CE (fwd+bwd)",
                shape=f"N={N},H={H},V={V}",
                eager_ms=round(eager_ms, 3) if eager_ms is not None else None,
                compile_ms=round(compile_ms, 3) if compile_ms is not None else None,
                triton_ms=round(triton_ms, 3),
                speedup_vs_eager=round(eager_ms / triton_ms, 2) if eager_ms is not None else None,
                speedup_vs_compile=round(compile_ms / triton_ms, 2) if compile_ms is not None else None,
                eager_peak_mib=round(eager_peak, 1) if eager_peak is not None else None,
                compile_peak_mib=round(compile_peak, 1) if compile_peak is not None else None,
                triton_peak_mib=round(triton_peak, 1),
                triton_bw_gbs=round(bw_gbs, 2),
                triton_tflops=round(tflops, 2),
                liger_ms=round(liger_ms, 3) if liger_ms is not None else None,
                liger_peak_mib=round(liger_peak, 1) if liger_peak is not None else None,
                speedup_vs_liger=round(liger_ms / triton_ms, 2) if liger_ms is not None else None,
                notes=f"eff. TFLOPS={tflops:.2f} vs peak; std logit={[N,V]} bf16={N*V*2/1024**2:.0f}MiB",
            )
        )
        del x, w, targets
        torch.cuda.empty_cache()

    return results


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    ceilings = measure_device_ceilings()
    print("=== Hardware Roofline Ceilings ===")
    print(json.dumps(ceilings, indent=2))

    all_results: list[BenchResult] = []
    all_results.extend(bench_fused_linear_ce())
    all_results.extend(bench_rmsnorm())
    all_results.extend(bench_rope())
    all_results.extend(bench_swiglu())

    print("\n=== Benchmark Results (bf16, fwd+bwd) ===")
    header = (
        f"{'Op':22} | {'Shape':24} | {'Eager(ms)':9} | {'Compile(ms)':11} | "
        f"{'Liger(ms)':9} | {'Triton(ms)':10} | {'vs Comp':7} | {'Peak E/C/L/T (MiB)':23} | {'Notes'}"
    )
    print(header)
    print("-" * len(header))
    for r in all_results:
        e_str = f"{r.eager_ms:.3f}" if r.eager_ms is not None else "OOM"
        c_str = f"{r.compile_ms:.3f}" if r.compile_ms is not None else "OOM"
        l_str = f"{r.liger_ms:.3f}" if r.liger_ms is not None else "-"
        sc_str = f"{r.speedup_vs_compile:.2f}x" if r.speedup_vs_compile is not None else "N/A"
        pe = f"{r.eager_peak_mib:.0f}" if r.eager_peak_mib is not None else "OOM"
        pc = f"{r.compile_peak_mib:.0f}" if r.compile_peak_mib is not None else "OOM"
        pl = f"{r.liger_peak_mib:.0f}" if r.liger_peak_mib is not None else "-"
        pt = f"{r.triton_peak_mib:.0f}"
        print(
            f"{r.op:22} | {r.shape:24} | {e_str:9} | {c_str:11} | "
            f"{l_str:9} | {r.triton_ms:10.3f} | {sc_str:7} | {f'{pe}/{pc}/{pl}/{pt}':23} | {r.notes}"
        )

    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(
        json.dumps({"ceilings": ceilings, "benchmarks": [asdict(r) for r in all_results]}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved raw results to {out_path}")


if __name__ == "__main__":
    main()
