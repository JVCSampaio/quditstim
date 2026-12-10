# QuditStim v0.1 — Bit-Sliced SIMD (AVX2) Pauli-Frame Simulator & Automatic Flag-FT Compiler for $\mathbb{F}_3$ Qutrit QEC

[![GitHub Actions](https://github.com/JVCSampaio/quditstim/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JVCSampaio/quditstim/actions/workflows/ci.yml)
[![C++20 AVX2](https://img.shields.io/badge/C%2B%2B20-AVX2%20256--way-blue)](#build--run)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**QuditStim v0.1** is a standalone C++20 + AVX2 (256-way SWAR) Pauli-frame simulator and automatic Flag-Fault-Tolerance (Flag-FT) compiler for **ternary ($\mathbb{F}_3$) CSS quantum error-correcting codes**, with a Python interface using `ctypes` and NumPy.

While *Stim* accelerated qubit ($\mathbb{F}_2$) QEC research by orders of magnitude, qutrit ($\mathbb{F}_3$) QEC experiments on trapped ions and multi-level superconducting transmons still rely heavily on slow Python loops. QuditStim brings **256-way bit-sliced AVX2 Pauli-frame propagation** and **exhaustive 1-fault Flag-FT compilation** to $\mathbb{F}_3$.

![QuditStim v0.1 Benchmark](benchmarks/quditstim_v01_benchmark.png)

---

## Core Architecture

1. **256-Way AVX2 Bit-Sliced $\mathbb{F}_3$ Engine (`include/quditstim_core.hpp`)**
   - Each qutrit Pauli plane ($X$ or $Z$) stores 256 shots in two `__m256i` bitplanes `(lo, hi)` (`0 -> (0,0)`, `1 -> (1,0)`, `2 -> (0,1)`).
   - **Negation / multiply-by-2 (`-a ≡ 2a mod 3`):** `0` instructions (register swap `(lo, hi) -> (hi, lo)`).
   - **Addition `(a + b) mod 3`:** `6` bitwise AVX2 instructions (`vpxor`, `vpor`, `vpandn`), applying classical finite-field bit-slicing (as used in M4RIE) to SIMD Pauli-frame propagation in QEC circuits.
   - **Exact 256-lane geometric skip sampler:** skips `std::log()` on `100%` of fault-free 256-shot gate batches (`>92%` of gates at $p = 3\times 10^{-4}$) with zero statistical approximation.
   - **Full circuit-level ternary noise:** 2-qutrit depolarizing channel (**80 equiprobable non-trivial Paulis** on `CSUM`), 1-qutrit preparation noise, and ternary readout errors.
   - **Portable C++20:** uses `<bit>` (`std::countr_zero`, `std::popcount`) with automatic scalar 64-way fallback when AVX2 is unavailable (GCC, Clang, and MSVC).

2. **Automatic Flag-FT Compiler & Interleaver (`CSSCodeF3::compile_sector_flags`)**
   - Compiles ternary CSS check and logical matrices for codes $(H_X, H_Z, L_X, L_Z)$ with `0`, `1`, or `2` flag qutrits per stabilizer.
   - **Automatic `+1/+2` CSUM interleaving:** prevents contiguous same-sign hooks from isolating 3 qutrits of a weight-4 logical in `PG(2,3) [[13,1,4]]_3` (cutting max hook-logical overlap from `3/4` to `1/4`, reducing exposure to single-fault hooks).
   - **Exhaustive 1-fault circuit audit:** enumerates every preparation, 2-qutrit `CSUM`, flag gate, and readout 1-fault; uses ternary flag charges $f \in \{1, 2\}$ (or $(f_1, f_2) \in \mathbb{F}_3^2 \setminus \{0\}$ for 2 flags) to synthesize $O(1)$ flag-conditioned lookup tables; automatically searches CSUM permutations when collisions exist (finding `0`-collision schedules for weight-9 `Hamming [[13,7,3]]_3`).

3. **Targeted Multi-Round Chao–Reichardt Protocol**
   - Supports `FullBare`, `TargetedBare` (re-measures only the triggered $X$ or $Z$ sector bare, minimizing the $O(p^2)$ corrective prefactor), and `TargetedFlagged`.

---

## Verified Benchmark Suite (5 Built-In $\mathbb{F}_3$ CSS Codes)

> **Literature & scope notes:**
> - The perfect qutrit Hamming code `[[10,6,3]]_3` has a non-CSS stabilizer description over $\mathbb{F}_9$. Its 81 syndromes distinguish the identity and all $10\times8$ single-qutrit Pauli errors. The CSS Hamming code implemented here is `[[13,7,3]]_3` over $\mathbb{F}_3$, with three independent weight-nine checks per sector. [Nonbinary stabilizer formalism](https://arxiv.org/abs/quant-ph/0005008)
> - The PG(2,3) and Golay constructions use the same self-orthogonal check space for X and Z and admit transversal qutrit Clifford operations. Eastin–Knill rules out a universal transversal encoded gate set for a code that detects arbitrary single-subsystem errors. [Eastin and Knill](https://arxiv.org/abs/0811.4262)
> - **v0.1 scope:** the adaptive protocol runs 1 confirmation round ($d_{\text{time}} = 2$), which caps $d=5$ codes (`Golay`, `Surface d=5`) at $\alpha \approx 2.0$. Full space-time DEM + ACR-BP / BP-OSD decoding over $\mathbb{F}_3$ to unlock $\alpha \to 3.0$ is scheduled for v0.2.

### 1. Single-fault stabilizer extraction audit

The compiler enumerates hook errors by stabilizer and Pauli sector. The counts below compare corrections and flag collisions using the exact syndrome of the resulting data error. They describe the extraction schedules. A full adaptive-circuit distance certificate would also require the noisy measurement histories and recovery branches. [Flag fault-tolerant error correction](https://arxiv.org/abs/1708.02246)

| Code | Flags/Stab | Unflagged 1-Fault Fails (Z / X) | Flagged 1-Fault Collisions (Z / X) | Status |
| :--- | :---: | :---: | :---: | :---: |
| `PG(2,3) [[13, 1, 4]]_3` | `1` *(interleaved)* | `0 / 0` | `0 / 0` | **PASS** |
| `Golay [[11, 1, 5]]_3` | `1` *(interleaved)* | `0 / 0` | `0 / 0` | **PASS** |
| `Hamming [[13, 7, 3]]_3` | `2` *(auto-perm)* | `0 / 0` | `0 / 0` | **PASS** |
| `Surface d=3 [[9, 1, 3]]_3` | `0` *(anti-hook N/Z)* | `0 / 0` | `0 / 0` | **PASS** |
| `Surface d=5 [[25, 1, 5]]_3` | `0` *(anti-hook N/Z)* | `0 / 0` | `0 / 0` | **PASS** |

### 2. Multi-Round Circuit-Level Results (2 FT Cycles, `TargetedBare`)

AMD Ryzen 5 5600, 6 cores / 12 threads, Windows 11 build 26300, AVX2 256-way, AMD Clang 23.0.0git. Each two-cycle point uses 8,192,000 shots. Throughput is measured at $p=0.0003$. The slope uses the two endpoints shown. Post-selection requires a clean measurement record and a zero final syndrome.

| Code | $p_L$ at 0.0003 | $p_L$ at 0.001 | Slope $\alpha$ | Post-selection at 0.001 (failed / accepted) | Accepted | Mshots/s (2 cycles) | Mshots/s (1 cycle) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PG(2,3) [[13,1,4]]_3` | 5.58e-4 | 5.87e-3 | 1.954 | 0 / 6,156,060 | 75.15% | 212.70 | 408.18 |
| `Golay [[11,1,5]]_3` | 5.16e-4 | 5.64e-3 | 1.986 | 0 / 6,455,341 | 78.80% | 250.99 | 483.77 |
| `Hamming [[13,7,3]]_3` | 1.18e-3 | 1.25e-2 | 1.962 | 0 / 6,533,945 | 79.76% | 262.38 | 485.87 |
| `Surface d=3 [[9,1,3]]_3` | 7.25e-5 | 8.78e-4 | 2.071 | 0 / 7,567,895 | 92.38% | 639.99 | 1269.24 |
| `Surface d=5 [[25,1,5]]_3` | 2.16e-4 | 2.48e-3 | 2.028 | 0 / 6,355,901 | 77.59% | 175.43 | 330.70 |

**Recovery failure metric.** A shot counts once toward $p_L$ if either sector has a nonzero residual syndrome after final decoding or the recovered frame has a nonzero logical projection. The dense lookup tables for PG(2,3), Golay, Hamming and Surface d=3 cover every syndrome in both sectors. Among the five built-ins, only the greedy fallback for Surface d=5 can leave a residual syndrome. At $p=0.001$, 20,337 of 8,192,000 shots failed recovery, including 4,997 with residual syndrome and zero logical projection.

The one-cycle throughput run uses 16,384,000 shots per code. Surface d=3 reached **1.27 billion shots/s**. [Full benchmark data](benchmarks/bench_results.json)

---

## Build & Run

### Linux (GCC / Clang)
```bash
make all
./quditstim_bench --shots 8192000 --json benchmarks/bench_results.json
python3 tests/test_quditstim.py
python3 scripts/plot_benchmarks.py
```

### Windows 11 (Clang / MinGW / MSVC)
```powershell
powershell -ExecutionPolicy Bypass -File build_quditstim.ps1
.\quditstim_bench.exe --shots 8192000 --json benchmarks\bench_results.json
python tests\test_quditstim.py
python scripts\plot_benchmarks.py
```

### Python Custom CSS Example
```python
import numpy as np
from python.quditstim import QuditCode

code = QuditCode.builtin("pg23")
res = code.simulate(p=1e-3, cycles=2, shots=4_096_000, confirm_mode="targeted_bare")
print(f"p_L={res.p_L_corr:.3e}, PS={res.fails_ps}/{res.acc_ps} ({res.accept_pct:.1f}%), {res.mshots_per_sec:.1f} Mshots/s")
```

---

## Roadmap (v0.2)
- Full space-time Detector Error Model (DEM) + Adaptive Cluster-Relay BP (ACR-BP) & $\mathbb{F}_3$ BP-OSD decoders to unlock $\alpha = 3.0$ scaling on $d = 5$ codes (`Golay [[11,1,5]]_3`, `Surface d=5 [[25,1,5]]_3`) and scale to large ternary qLDPC codes.
- Bit-sliced $\mathbb{F}_5$ (ququints) and $\mathbb{F}_7$ engines.
- Magic-state $|H_+\rangle$ distillation benchmarks on `PG(2,3) [[13,1,4]]_3` and `Golay [[11,1,5]]_3`.
