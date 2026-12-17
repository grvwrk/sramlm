# sramlm

fused triton kernels for llm training. main piece is a fused linear cross-entropy that never materializes the `[B×T, V]` logit matrix in hbm. plus rmsnorm, rope, swiglu.

from-scratch reimplementation, inspired by [cut cross-entropy](https://arxiv.org/abs/2411.09009) and [liger kernel](https://arxiv.org/abs/2410.10989). not claiming anything new vs liger. the point is to build it, verify it, and measure it honestly.

## status

complete. all kernels, gradcheck/parity tests, benchmarks, roofline analysis, and an end-to-end training run are implemented and measured on an rtx 4050 laptop gpu.

- [x] fused linear cross-entropy, forward + backward
- [x] `torch.autograd.Function` wrapper
- [x] fused rmsnorm, rope, swiglu
- [x] gradcheck / parity tests (91/91 pytest tests passing)
- [x] benchmarks vs eager, `torch.compile`, `liger-kernel`
- [x] roofline analysis
- [x] end-to-end run in a small llama-style training loop

## why

with a large vocab, the logit matrix `[B×T, V]` is the biggest activation in the whole model. standard cross-entropy writes it to hbm, reads it back, then does it again for backward. most of that traffic is avoidable.

the idea: tile over the vocab dimension in sram, keep a running max and sum (online softmax), compute the loss and the gradient without ever writing the full logits out.

## scope

**fused linear cross-entropy** is the main thing.
- vocab-chunked, numerically stable online softmax
- forward + backward in one custom `autograd.Function`
- bf16/fp16/fp32 inputs, fp32 accumulation (and fp64 path for `gradcheck`), fp32 loss output

**rmsnorm, rope, swiglu** are supporting ops, kept simple. `torch.compile` already fuses these decently, so there is no assumption of a win here.

## how it's verified

- **correctness:** `torch.autograd.gradcheck` in `float64` + parity against the plain pytorch reference
- **speed:** `triton.testing.do_bench` vs eager, `torch.compile`, and `liger-kernel`
- **why it's fast (or not):** empirical roofline / bandwidth analysis per kernel
- **end to end:** loss parity, peak memory, and tokens/sec in a small llama-style training loop

## results

measured on an nvidia rtx 4050 laptop gpu (20 sms, 6 gb vram, torch `2.11.0+cu130`, triton `3.6.0`, `liger-kernel 0.8.7`, `bf16` fwd+bwd via `triton.testing.do_bench`). full analysis lives in a separate report. raw numbers are in `bench/results.json` and `train/train_results.json`.

### hardware ceilings (empirical)

- **hbm copy bandwidth:** `174.05 GB/s`
- **bf16 gemm compute:** `23.56 TFLOPS`
- **ridge point:** `135.38 FLOP/B`

### fused linear cross-entropy (`bf16`, fwd+bwd)

| shape (`N, H, V`) | eager (ms) | `torch.compile` (ms) | `liger` (ms) | `sramlm` (ms) | vs compile | vs liger | peak extra mem E / C / L / T (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024, 1024, 32768` | 15.459 | 9.831 | 50.897 | 26.326 | 0.37x | 1.93x | 384 / 130 / 68 / 198 |
| `2048, 1024, 50257` | 50.417 | 35.457 | 80.365 | 59.546 | 0.60x | 1.35x | 1178 / 298 / 108 / 306 |
| `2048, 1024, 128256` | 118.230 | 68.299 | 390.246 | 151.614 | 0.45x | 2.57x | 3006 / 756 / 262 / 764 |
| `4096, 1024, 128256` | 548.134 | 136.412 | 402.560 | 299.801 | 0.46x | 1.34x | 6012 / 1260 / 274 / 776 |

columns: E = eager, C = `torch.compile`, L = `liger`, T = `sramlm`. the `liger` column uses `LigerFusedLinearCrossEntropyLoss` with default chunking (`chunk_mem_const=1`).

**takeaways:**
- **speed vs compile:** `torch.compile` is fastest at every shape (`9.8–136.4 ms`). `cublas` runs 3 gemms (`fwd`, `dx`, `dw`); our zero-atomic recomputation backward does 5 (`fwd`, `dx` recompute + `dx`, `dw` recompute + `dw`), at up to `10.77` effective TFLOPS.
- **speed vs liger:** against liger's default chunking, `sramlm` is `1.34x–2.57x` faster. default liger uses 32–64 chunks here and re-reads the `[V, H]` weight once per chunk, which is why its time is flat from `N=2048` to `N=4096` at `V=128256`. with a larger chunk size (`chunk_mem_const=16`, 8 chunks), liger runs `N=4096, V=128256` in `134.3 ms` (median of 5), which is `2.23x` faster than `sramlm` and level with `torch.compile`. so `sramlm` does not beat a tuned liger. memory for the tuned liger run was not measured.
- **memory:** `sramlm` never materializes `[N, V]` logits in hbm, but its backward keeps a flat fp32 `dw_acc` buffer (`V × H × 4B ≈ 501 MiB` at `H=1024, V=128256`) next to the bf16 `dw` output (`250.5 MiB`). that flat `~751 MiB` footprint makes `sramlm` use **more** extra memory than `torch.compile` at the first three shapes, and it **only wins over `torch.compile` at large `N`** (`776` vs `1260` MiB at `N=4096`), where compile's `[N, V]` logit tensor grows with `N`. default `liger` uses the least memory (`68–274 MiB`).

### supporting ops (`bf16`, fwd+bwd)

| op | shape | eager (ms) | `torch.compile` (ms) | `sramlm` (ms) | vs compile | achieved bw (GB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rmsnorm` | `(2048, 1024)` | 0.980 | 0.160 | 0.134 | 1.20x | 156.97 |
| `rmsnorm` | `(2048, 2048)` | 2.900 | 0.375 | 0.234 | 1.60x | 178.99* |
| `rmsnorm` | `(4096, 4096)` | 13.522 | 1.313 | 0.981 | 1.34x | 171.02 |
| `rope q+k` | `B=4,Hq=16,Hk=4,T=512,D=64` | 1.065 | 0.118 | 0.211 | 0.56x | 99.79 |
| `rope q+k` | `B=4,Hq=32,Hk=8,T=512,D=128` | 6.796 | 0.742 | 0.524 | 1.41x | 160.47 |
| `swiglu` | `(2048, 2816)` | 2.926 | 0.543 | 0.542 | 1.00x | 170.39 |
| `swiglu` | `(2048, 5632)` | 5.908 | 1.066 | 1.060 | 1.01x | 174.15 |

all three ops have low arithmetic intensity (`AI = 0.69–0.80 FLOP/B` vs `135.38 FLOP/B` ridge), so they are memory-bound. `rmsnorm` beats `torch.compile` by `1.20x–1.60x`; `swiglu` is a tie; `rope` loses at `D=64` (`0.56x`) due to per-head launch granularity and wins at `D=128` (`1.41x`).

*\*`rmsnorm (2048, 2048)` reaches `178.99 GB/s`, above the `174.05 GB/s` hbm copy ceiling, because its `8 MiB` per-tensor working set is partially served from L2 cache rather than hbm.*

### end-to-end mini-llama training (`bf16`, `B=4, T=512, H=512, V=65536, 4 layers, 30 steps`)

| mode | step 0 loss | final loss | peak vram (MiB) | ms/step | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eager` | 11.2730 | 9.8587 | 2370.7 | 84.49 | 24,240 |
| `compile` | 11.2729 | 9.8584 | 1080.5 | 51.80 | 39,538 |
| `sramlm` | 11.2730 | 9.8589 | 966.7 | 74.03 | 27,664 |

max `|loss_eager - loss_sramlm|` across all 30 steps: `0.00019` (fp32 loss output). `sramlm` has the lowest peak vram (`2.45x` less than eager, `113.8 MiB` less than `torch.compile`) and is `1.14x` faster than eager, while `torch.compile` keeps the throughput lead (`39,538` vs `27,664` tok/s).

## limitations

- slower than `torch.compile` on fused linear cross-entropy at every measured shape
- slower than liger with a larger chunk size at `N=4096, V=128256`
- 5-gemm recomputation backward and a flat fp32 `dw_acc` buffer; the memory win over `torch.compile` only shows up at large `N`
- all numbers come from one laptop gpu; nothing here is tested on other hardware

## layout

```
sramlm/
├── sramlm/
│   ├── __init__.py
│   └── kernels/
│       ├── __init__.py
│       ├── fused_linear_ce.py
│       ├── rmsnorm.py
│       ├── rope.py
│       └── swiglu.py
├── tests/
│   ├── test_end_to_end_model.py
│   ├── test_fused_linear_ce.py
│   └── test_supporting_ops.py
├── bench/
│   ├── benchmark_kernels.py
│   └── results.json
├── train/
│   ├── train_llama.py
│   └── train_results.json
├── LICENSE
├── pyproject.toml
└── README.md
```

## install

```bash
git clone https://github.com/grvwrk/sramlm
cd sramlm
pip install -e .
```

needs a cuda gpu, pytorch, and triton.

## references

- wijmans et al., *cut your losses in large-vocabulary language models*, [arXiv:2411.09009](https://arxiv.org/abs/2411.09009)
- hsu et al., *liger kernel: efficient triton kernels for llm training*, [arXiv:2410.10989](https://arxiv.org/abs/2410.10989)

## license

mit