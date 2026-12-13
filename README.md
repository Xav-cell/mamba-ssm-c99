# mamba-ssm-c99

A from-scratch, readable ISO C99 reference implementation of the **Mamba (S6) Selective State Space Model** mechanism, written for understanding how selective discretization, Blelloch associative parallel prefix scans, exact analytical backpropagation, and $O(1)$-state autoregressive stepping work under the hood.

> **Scope note:** This repository is a **mechanism reference and verification sandbox**, not an inference runtime for pretrained checkpoints. **No pretrained weights or HuggingFace model loaders are included.** All tests and benchmarks verify mathematical correctness (scan parity, step parity, and `float64` central finite-difference gradient checks) and synthetic-task scaling behavior.

## What's Implemented

- **`include/mamba.h` & `src/mamba.c`** — Pure ISO C99 (`float64`, zero external dependencies) Selective SSM (S6) block:
  - Split input projections ($U, Z$), depthwise 1D causal convolution (`d_conv=4`), SiLU activation, input-dependent selective parameters ($\Delta_t = \text{softplus}(\cdot), B_t, C_t$), S4D-Real negative diagonal $A = -\exp(A_{\log})$, and zero-order hold (ZOH) discretization ($\bar{A}_t = \exp(\Delta_t A), \bar{B}_t = \Delta_t B_t$).
  - **Blelloch Associative Parallel Prefix Scan** (`mamba_associative_scan_f64`) using the affine recurrence monoid $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$ over power-of-2 padded trees.
  - **Exact Analytical Backpropagation** (`mamba_block_backward`) through output projection, SiLU gate, reverse-time S6 BPTT + ZOH discretization, selective projections, depthwise causal Conv1D, and input projections.
  - **$O(1)$-State Autoregressive Step** (`mamba_block_step`) maintaining a fixed-size conv sliding window and recurrent state `[d_inner × d_state]`, independent of sequence length $N$.
  - **Toy Mamba-LM Wrapper + AdamW** (`mamba_lm_t`) and an **$O(N^2)$ Causal Self-Attention baseline** (`causal_attention_f64`) for controlled scaling comparisons.
- **`tests/test_suite.c`** — 6 verification tests covering Blelloch scan parity, parallel-vs-sequential S6 parity, $O(1)$-step parity, `float64` central finite-difference gradient checks across all 232 S6 block parameters + `dX` + full Mamba-LM cross-entropy loss, and long-sequence ZOH stability (`T=512`).
- **`src/bench_main.c` & `tools/plot_scaling.py`** — Synthetic Selective Copying training and $N = 64 \dots 4096$ scaling benchmark with Matplotlib figure generation (`results/mamba_vs_attention_scaling.png`).

## Verification & Benchmark Results

Compiled with GCC 12.2.0 (`-O3 -std=c99 -Wall -Wextra -Werror -lm`):

### 1. Parity, Gradient Checks & Sanitizers
- **Unit + Grad-Check Suite (`make test`)**: **6 / 6 passed**
- **ASan + UBSan Suite (`make asan`)**: **6 / 6 passed (0 leaks, 0 UB)**
- **Blelloch Parallel Scan vs. Sequential Recurrence (`T=1,7,19,64,73`)**: `max_abs_err = 2.220e-16`
- **S6 Block Parallel Scan vs. Sequential & $O(1)$ Step Parity**: `max_abs_err = 0.000e+00`
- **Central Finite-Difference Grad-Check (all 232 S6 Block Params)**: `max_rel_err = 4.173e-09` (`dX = 3.062e-09`)
- **End-to-End Mamba-LM Cross-Entropy Grad-Check**: `max_rel_err = 4.573e-07` (`< 1e-6`)

### 2. Synthetic Selective Copying Task (`4,280` Params, 45 Epochs, `3.21 s`)
Task: 2 signal symbols placed at random variable-gap positions inside a `BLANK`-padded sequence, followed by `RECALL` tokens requiring exact ordered recall (6 payload symbols, 160 train / 60 held-out test sequences).

| Epoch | Train Loss | Train Acc | Test Loss | Test Acc |
|---:|---:|---:|---:|---:|
| 1 | 1.8920 | 21.25% | 1.7756 | 25.00% |
| 10 | 1.7830 | 19.69% | 1.6391 | 25.00% |
| 20 | 0.5561 | 80.31% | 0.4165 | 87.50% |
| 30 | 0.0266 | 99.69% | 0.2704 | 95.00% |
| 45 | 0.0000 | **100.00%** | 0.2162 | **97.50%** |

### 3. $O(N)$ Mamba S6 vs. $O(N^2)$ Causal Self-Attention (`d=32, d_in=64, d_st=16`)

| Seq $N$ | Mamba (ms) | Causal Attn (ms) | Speedup | Mamba $O(1)$ State | Attn $O(N)$ KV | Attn $O(N^2)$ Scratch |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.402 | 0.051 | 0.04× | 10.00 KB | 32.0 KB | 32.0 KB |
| 256 | 5.499 | 1.122 | 0.20× | 10.00 KB | 128.0 KB | 512.0 KB |
| 512 | 10.982 | 4.572 | 0.42× | 10.00 KB | 256.0 KB | 2,048.0 KB |
| 1024 | 22.371 | 17.148 | 0.77× | 10.00 KB | 512.0 KB | 8,192.0 KB |
| 2048 | 45.064 | 106.942 | **2.37×** | 10.00 KB | 1,024.0 KB | 32,768.0 KB |
| 4096 | 97.157 | 274.892 | **2.83×** | **10.00 KB** | 2,048.0 KB | 131,072.0 KB |

![Mamba S6 vs Causal Attention Scaling and Selective Copying](results/mamba_vs_attention_scaling.png)

## Quick Start

```bash
make test   # Build and run 6 unit, scan-parity, and finite-difference gradient tests
make asan   # AddressSanitizer + UndefinedBehaviorSanitizer verification
make plot   # Synthetic Selective Copying training + scaling benchmark + plot
```

## License

MIT License — see [LICENSE](LICENSE).
