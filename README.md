# sramlm

fused triton kernels for llm training. main piece is a fused linear cross-entropy that never materializes the `[B×T, V]` logit matrix in hbm. plus rmsnorm, rope, swiglu.

from-scratch reimplementation, inspired by [cut cross-entropy](https://arxiv.org/abs/2411.09009) and [liger kernel](https://arxiv.org/abs/2410.10989). not claiming anything new vs liger. the point is to build it, verify it, and measure it honestly.

## status

complete. all kernels, gradcheck/parity tests, benchmarks vs `torch.compile`, roofline analysis, and end-to-end mini-llama training verification are implemented and measured on an rtx 4050 laptop gpu.

- [x] fused linear cross-entropy, forward
- [x] fused linear cross-entropy, backward
- [x] `torch.autograd.Function` wrapper
- [x] fused rmsnorm
- [x] fused rope
- [x] fused swiglu
- [x] gradcheck for every kernel (91/91 pytest tests passing)
- [x] benchmarks vs `torch.compile`
- [x] roofline analysis
- [x] end-to-end run in a small training loop

## why

with a large vocab, the logit matrix `[B×T, V]` is the biggest activation in the whole model. standard cross-entropy writes it to hbm, reads it back, then does it again for backward. most of that traffic is avoidable.

the idea: tile over the vocab dimension in sram, keep a running max and sum (online softmax), compute the loss and the gradient without ever writing the full logits out.

## planned scope

**fused linear cross-entropy** is the main thing.
- vocab-chunked, numerically stable online softmax
- forward + backward in one custom `autograd.Function`
- bf16 inputs, fp32 accumulation

**rmsnorm, rope, swiglu** are supporting ops. kept simple. `torch.compile` already fuses these decently, so i'm not assuming a win here.

## how it will be verified

- **correctness:** `torch.autograd.gradcheck` + comparison against the plain pytorch reference
- **speed:** `triton.testing.do_bench` vs eager and `torch.compile`
- **why it's fast (or not):** roofline / bandwidth analysis per kernel
- **end to end:** peak memory and tokens/sec in a small nanogpt-style training loop

## results

measured on an nvidia rtx 4050 laptop gpu (20 sms, 6 gb vram, torch `2.11.0+cu130`, triton `3.6.0`, `bf16` fwd+bwd via `triton.testing.do_bench`).

### hardware ceilings (empirical)

- **hbm copy bandwidth:** `174.04 GB/s`
- **bf16 gemm compute:** `27.30 TFLOPS`
- **ridge point:** `156.87 FLOP/B`

### fused linear cross-entropy (`bf16`, fwd+bwd)

| shape (`N, H, V`) | eager (ms) | `torch.compile` (ms) | `sramlm` (ms) | vs compile | peak extra mem E / C / T (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1024, 1024, 32768` | 15.482 | 21.637 | 26.679 | 0.81x | 384 / 64 / 132 |
| `2048, 1024, 50257` | 54.402 | 35.482 | 59.614 | 0.60x | 1178 / 196 / 204 |
| `2048, 1024, 128256` | 118.427 | 68.290 | 151.200 | 0.45x | 3006 / 501 / 510 |
| `4096, 1024, 128256` | 610.493 | 136.396 | 296.120 | 0.46x | 6012 / 1002 / 518 |

**honest takeaway:** `torch.compile` wins on raw speed (`0.45x–0.81x`) because `cublas` runs 3 gemms (`fwd`, `dx`, `dw`), while our zero-atomic recomputation backward does 5 gemms (`fwd`, `dx` recompute + `dx`, `dw` recompute + `dw`) at up to `10.90` effective TFLOPS. where `sramlm` wins is memory scaling and beating eager on large batches (`2.06x` faster than eager at `N=4096, V=128256`): the `[N, V]` logit matrix is never materialized (`< 1 MiB` extra in forward; peak backward memory stays ~constant at `510–518 MiB` for `dw_acc` in fp32 while `torch.compile` grows linearly to `1002 MiB` and eager hits `6012 MiB` / `610 ms`).

### supporting ops (`bf16`, fwd+bwd)

| op | shape | eager (ms) | `torch.compile` (ms) | `sramlm` (ms) | vs compile | achieved bw (GB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rmsnorm` | `(2048, 1024)` | 0.974 | 0.159 | 0.142 | 1.12x | 148.07 |
| `rmsnorm` | `(2048, 2048)` | 2.977 | 0.374 | 0.233 | 1.61x | 180.32 |
| `rmsnorm` | `(4096, 4096)` | 13.534 | 1.545 | 1.092 | 1.42x | 153.73 |
| `rope q+k` | `B=4,Hq=16,Hk=4,T=512,D=64` | 1.079 | 0.118 | 0.211 | 0.56x | 99.81 |
| `rope q+k` | `B=4,Hq=32,Hk=8,T=512,D=128` | 6.806 | 0.762 | 0.589 | 1.29x | 142.93 |
| `swiglu` | `(2048, 2816)` | 3.019 | 0.541 | 0.542 | 1.00x | 170.30 |
| `swiglu` | `(2048, 5632)` | 5.920 | 1.056 | 1.058 | 1.00x | 174.38 |

all three supporting ops are memory-bandwidth bound (`AI = 0.69–0.80 FLOP/B` vs `156.87 FLOP/B` ridge). `rmsnorm` beats `torch.compile` by `1.12x–1.61x` and `swiglu` matches `torch.compile` at `1.00x` (saturating the `174.04 GB/s` hbm ceiling); `rope` loses to `torch.compile` at `D=64` due to per-head launch granularity and beats it (`1.29x`) at `D=128`.

### end-to-end mini-llama training (`bf16`, `B=4, T=512, H=512, V=65536, 4 layers, 30 steps`)

| mode | step 0 loss | final loss | peak vram (MiB) | ms/step | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eager` | 11.2730 | 9.8587 | 2370.7 | 81.43 | 25,151 |
| `compile` | 11.2729 | 9.8584 | 1080.5 | 51.14 | 40,050 |
| `sramlm` | 11.2500 | 9.8750 | 966.7 | 74.73 | 27,405 |

max `|loss_eager - loss_sramlm|` across all 30 steps: `0.03096` (bf16 loss rounding). `sramlm` uses the lowest peak vram (**2.45x** less than eager, **113.8 MiB** less than `torch.compile`) and runs **1.09x** faster than eager, while `torch.compile` retains the throughput lead (`40,050` vs `27,405` tok/s) via `cublas` gemms.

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