"""End-to-end mini Llama-style training loop comparing eager, torch.compile, and sramlm."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sramlm.kernels.fused_linear_ce import fused_linear_cross_entropy
from sramlm.kernels.rmsnorm import fused_rmsnorm
from sramlm.kernels.rope import fused_rope
from sramlm.kernels.swiglu import fused_swiglu


@dataclass
class ModelConfig:
    vocab_size: int = 65536
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_layers: int = 4
    num_heads: int = 8
    num_kv_heads: int = 4
    max_seq_len: int = 512


def _eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(x.dtype)


def _eager_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    half = q.shape[-1] // 2
    cos_b = cos[None, None, : q.shape[2], :]
    sin_b = sin[None, None, : q.shape[2], :]
    qh = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    kh = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return q * cos_b + qh * sin_b, k * cos_b + kh * sin_b


def _eager_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, use_fused: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.use_fused = use_fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused:
            return fused_rmsnorm(x, self.weight, self.eps)
        return _eager_rmsnorm(x, self.weight, self.eps)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, use_fused: bool = False):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.use_fused = use_fused

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_fused:
            q, k = fused_rope(q, k, cos, sin)
        else:
            q, k = _eager_rope(q, k, cos, sin)

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig, use_fused: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.use_fused = use_fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = fused_swiglu(gate, up) if self.use_fused else _eager_swiglu(gate, up)
        return self.down_proj(act)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, use_fused: bool = False):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, use_fused=use_fused)
        self.attn = CausalSelfAttention(cfg, use_fused=use_fused)
        self.mlp_norm = RMSNorm(cfg.hidden_size, use_fused=use_fused)
        self.mlp = SwiGLUMLP(cfg, use_fused=use_fused)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MiniLlama(nn.Module):
    def __init__(self, cfg: ModelConfig, use_fused: bool = False):
        super().__init__()
        self.cfg = cfg
        self.use_fused = use_fused
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(cfg, use_fused=use_fused) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, use_fused=use_fused)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        head_dim = cfg.hidden_size // cfg.num_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        cos = self.cos_cached[: input_ids.shape[1]].to(x.dtype)
        sin = self.sin_cached[: input_ids.shape[1]].to(x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.norm(x)

        if self.use_fused:
            return fused_linear_cross_entropy(x, self.lm_head.weight, targets)
        logits = self.lm_head(x)
        return F.cross_entropy(logits.view(-1, self.cfg.vocab_size).float(), targets.view(-1))


@dataclass
class TrainSummary:
    mode: str
    steps: int
    batch_size: int
    seq_len: int
    vocab_size: int
    step0_loss: float | None
    final_loss: float | None
    losses: list[float]
    peak_vram_mib: float | None
    avg_ms_per_step: float | None
    tokens_per_sec: float | None
    status: str = "ok"


def _make_deterministic_batches(
    steps: int, batch_size: int, seq_len: int, vocab_size: int, seed: int = 1234
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generate a learnable repeating bigram-biased token stream so loss decreases visibly."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # Create a structured Markov/pattern signal mixed with noise so AdamW drops loss cleanly
    num_patterns = 64
    patterns = torch.randint(0, vocab_size, (num_patterns, seq_len + 1), generator=gen, device="cuda")
    batches = []
    for _ in range(steps):
        idx = torch.randint(0, num_patterns, (batch_size,), generator=gen, device="cuda")
        seq = patterns[idx]
        batches.append((seq[:, :-1].contiguous(), seq[:, 1:].contiguous()))
    return batches


def run_training(
    mode: str,
    cfg: ModelConfig,
    init_state: dict[str, torch.Tensor],
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    warmup_steps: int = 5,
) -> TrainSummary:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    use_fused = mode == "sramlm"
    model = MiniLlama(cfg, use_fused=use_fused).to(device="cuda", dtype=torch.bfloat16)
    model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    train_fn = torch.compile(model) if mode == "compile" else model
    losses: list[float] = []
    step_times_ms: list[float] = []
    batch_size, seq_len = batches[0][0].shape

    try:
        for step, (inp, tgt) in enumerate(batches):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = train_fn(inp, tgt)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            losses.append(float(loss.item()))
            if step >= warmup_steps:
                step_times_ms.append(dt_ms)

        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
        avg_ms = sum(step_times_ms) / len(step_times_ms)
        toks_per_sec = (batch_size * seq_len) / (avg_ms * 1e-3)
        return TrainSummary(
            mode=mode,
            steps=len(batches),
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=cfg.vocab_size,
            step0_loss=round(losses[0], 4),
            final_loss=round(losses[-1], 4),
            losses=losses,
            peak_vram_mib=round(peak_mib, 1),
            avg_ms_per_step=round(avg_ms, 2),
            tokens_per_sec=round(toks_per_sec, 0),
        )
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return TrainSummary(
            mode=mode,
            steps=len(batches),
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=cfg.vocab_size,
            step0_loss=None,
            final_loss=None,
            losses=[],
            peak_vram_mib=None,
            avg_ms_per_step=None,
            tokens_per_sec=None,
            status="OOM",
        )
    finally:
        del model, opt
        torch.cuda.empty_cache()


def main():
    assert torch.cuda.is_available(), "CUDA required"
    cfg = ModelConfig(
        vocab_size=65536,
        hidden_size=512,
        intermediate_size=1408,
        num_layers=4,
        num_heads=8,
        num_kv_heads=4,
        max_seq_len=512,
    )
    steps = 30
    batch_size = 4
    seq_len = 512  # N = 2048 tokens/step

    torch.manual_seed(0)
    ref_model = MiniLlama(cfg, use_fused=False).to(device="cuda", dtype=torch.bfloat16)
    init_state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    del ref_model
    torch.cuda.empty_cache()

    batches = _make_deterministic_batches(steps, batch_size, seq_len, cfg.vocab_size)

    summaries: list[TrainSummary] = []
    for mode in ("eager", "compile", "sramlm"):
        s = run_training(mode, cfg, init_state, batches, warmup_steps=5)
        summaries.append(s)

    eager_losses = summaries[0].losses
    print("\n=== End-to-End Mini-Llama Training (bf16, B=4, T=512, H=512, V=65536, 4 layers, 30 steps) ===")
    header = f"{'Mode':10} | {'Status':6} | {'Step0 Loss':10} | {'Final Loss':10} | {'Peak VRAM (MiB)':15} | {'ms/step':8} | {'tok/s':8}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        s0 = f"{s.step0_loss:.4f}" if s.step0_loss is not None else "N/A"
        sf = f"{s.final_loss:.4f}" if s.final_loss is not None else "N/A"
        pv = f"{s.peak_vram_mib:.1f}" if s.peak_vram_mib is not None else "OOM"
        ms = f"{s.avg_ms_per_step:.2f}" if s.avg_ms_per_step is not None else "N/A"
        ts = f"{s.tokens_per_sec:.0f}" if s.tokens_per_sec is not None else "N/A"
        print(f"{s.mode:10} | {s.status:6} | {s0:10} | {sf:10} | {pv:15} | {ms:8} | {ts:8}")

    sram_losses = summaries[2].losses
    if eager_losses and sram_losses:
        max_diff = max(abs(a - b) for a, b in zip(eager_losses, sram_losses))
        print(f"\nMax |loss_eager - loss_sramlm| across all {steps} steps: {max_diff:.5f}")

    out_path = Path(__file__).with_name("train_results.json")
    out_path.write_text(json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8")
    print(f"Saved training results to {out_path}")


if __name__ == "__main__":
    main()
