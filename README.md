# QuditStim

Simulate quantum error correction on qutrits. QuditStim takes ternary CSS check matrices, builds flagged syndrome-extraction circuits and measures how often recovery fails under circuit-level noise.

[![Linux and Windows CI](https://github.com/JVCSampaio/quditstim/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JVCSampaio/quditstim/actions/workflows/ci.yml)
[Releases](https://github.com/JVCSampaio/quditstim/releases) · [MIT license](LICENSE)

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Extraction audit](#extraction-audit)

## Quick start

### Install the Python package

Use 64-bit CPython 3.9+ on x86-64 with AVX2 and BMI1. The wheels bundle the
native engine. Pick the command for your platform in a fresh virtual environment.

```powershell
# Windows x64
python -m pip install https://github.com/JVCSampaio/quditstim/releases/download/v0.1.1/quditstim-0.1.1-cp39-abi3-win_amd64.whl
```

```bash
# Linux x86-64, glibc 2.28+
python3 -m pip install https://github.com/JVCSampaio/quditstim/releases/download/v0.1.1/quditstim-0.1.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

```python
from quditstim import QuditCode

r = QuditCode.builtin("pg23").simulate(p=0, cycles=2, shots=4096, threads=1)
assert r.audit_passed and r.fails_corr == 0 and r.shots == 4096
print(f"{r.fails_corr} failures in {r.shots} shots")
```

Expected output from the noiseless example

```text
0 failures in 4096 shots
```

The assertion checks the extraction audit, the recovery count and the number of shots. For a noisy experiment, change `p=0` to `p=0.001` and remove the zero-failure assertion.

Run `quditstim --shots 262144 --threads 1` for a short benchmark. The simulator
rounds shot budgets up to a multiple of 256. Use the returned `shots` count
and fix the thread count and seed when comparing runs.

### Build from source

To install with a local C++20 compiler, run `python -m pip install .` in this
checkout. Use MSVC on Windows or GCC/Clang on Linux.
For the standalone benchmark and development tests, build the C++20 command-line simulator and shared library. The Python interface uses NumPy. The benchmark plot also requires Matplotlib.

**Linux** · GCC or Clang, GNU Make

```bash
python3 -m pip install numpy matplotlib
make all
python3 tests/test_quditstim.py
```

**Windows** · PowerShell and a C++20 compiler with AVX2 support. For MSVC, use an x64 Developer PowerShell.

```powershell
python -m pip install numpy matplotlib
powershell -ExecutionPolicy Bypass -File build_quditstim.ps1
python tests/test_quditstim.py
```

### Simulate a qutrit memory

Run this example after installing the package. It estimates the probability that recovery fails after two cycles at a physical error probability of 0.001.

```python
from quditstim import QuditCode

code = QuditCode.builtin("pg23")
result = code.simulate(p=0.001, cycles=2, shots=1_024_000)
print(f"Recovery failures: {result.fails_corr:,} / {result.shots:,}")
```

To use your own code, pass its X and Z check matrices and logical generators to `QuditCode.from_css_matrices`. The test suite includes a [complete NumPy example](tests/test_quditstim.py).

## Benchmarks

**What a shot measures.** Each shot runs a memory experiment and contributes to aggregate recovery statistics. Returning every measurement from a general circuit simulator has a different cost. Compare throughput only with matched circuits, noise, confirmation rules, thread counts and outputs.

**Surface d=3 reached 1.27 billion shots/s for one cycle and 640 million shots/s for two.** A shot is one simulated memory experiment. Both measurements used targeted bare confirmation at physical error probability 3e-4 on an AMD Ryzen 5 5600 (6 cores, 12 threads), Windows 11 build 26300, AMD Clang 23.0.0git and AVX2.

![Recovery failure versus physical error probability, and throughput for five qutrit codes](benchmarks/quditstim_v01_benchmark.png)

### Throughput

Million shots per second, with 16,384,000 shots per one-cycle point and 8,192,000 per two-cycle point.

| Code | 1 cycle | 2 cycles |
| --- | ---: | ---: |
| PG(2,3) | 408.18 | 212.70 |
| Golay | 483.77 | 250.99 |
| Hamming | 485.87 | 262.38 |
| Surface d=3 | 1269.24 | 639.99 |
| Surface d=5 | 330.70 | 175.43 |

### Recovery failure

A shot fails if final decoding leaves a nonzero syndrome in either sector or a nonzero logical projection. The table gives failure probabilities after two cycles. The slope α is estimated from the two physical error probabilities shown.

| Code | p = 3e-4 | p = 1e-3 | α |
| --- | ---: | ---: | ---: |
| PG(2,3) | 5.58e-4 | 5.87e-3 | 1.954 |
| Golay | 5.16e-4 | 5.64e-3 | 1.986 |
| Hamming | 1.18e-3 | 1.25e-2 | 1.962 |
| Surface d=3 | 7.25e-5 | 8.78e-4 | 2.071 |
| Surface d=5 | 2.16e-4 | 2.48e-3 | 2.028 |

At p = 1e-3, Surface d=5 had 20,337 failed recoveries. Of these, 4,997 had a residual syndrome and zero logical projection after greedy decoding. The dense lookup tables for the other four codes cover every syndrome in both sectors.

<details>
<summary>Post-selection counts and reproduction commands</summary>

Post-selection requires a clean measurement record and zero final syndrome. At p = 1e-3, the simulator observed zero failures among accepted shots for each code.

| Code | Accepted shots | Acceptance |
| --- | ---: | ---: |
| PG(2,3) | 6,156,060 | 75.15% |
| Golay | 6,455,341 | 78.80% |
| Hamming | 6,533,945 | 79.76% |
| Surface d=3 | 7,567,895 | 92.38% |
| Surface d=5 | 6,355,901 | 77.59% |

On Linux, run the following from the repository root. On Windows use `.\quditstim_bench.exe` and `python`.

```bash
./quditstim_bench --shots 8192000 --json benchmarks/bench_results.json
python3 scripts/plot_benchmarks.py
```

[Full benchmark data (JSON)](benchmarks/bench_results.json)

</details>

## Extraction audit

The compiler orders controlled-sum (CSUM) gates and uses ternary flag readings to distinguish propagated errors. It checks each stabilizer schedule by injecting individual faults and comparing data errors using their exact syndromes. All five built-ins produced zero unflagged failures and zero flagged collisions in both sectors. Certifying the distance of the full adaptive circuit would additionally require checking noisy measurement histories and recovery branches. [Flag fault-tolerant error correction](https://arxiv.org/abs/1708.02246)

| Code | Parameters | Flags per check¹ |
| --- | --- | ---: |
| PG(2,3) | [[13,1,4]]₃ | 1 |
| Golay | [[11,1,5]]₃ | 1 |
| Hamming | [[13,7,3]]₃ | 2 |
| Surface d=3 | [[9,1,3]]₃ | 0 |
| Surface d=5 | [[25,1,5]]₃ | 0 |

¹ Flagged schedules apply to checks of weight four or higher. For the Hamming code the compiler searches gate orders for its weight-nine checks.

## Simulation model

The C++ engine tracks X and Z Pauli frames over the field F₃. Two bitplanes encode 256 shots in parallel with AVX2. Swapping the planes negates a trit. The noise sampler skips fault-free batches and samples the 80 nonidentity two-qutrit Pauli errors at a faulty CSUM, with separate preparation and readout errors. [Simulator source](include/quditstim_core.hpp)

The benchmark uses `TargetedBare`, which remeasures the triggered sector with a bare confirmation circuit. The simulator also supports full bare confirmation and targeted flagged confirmation.

### Code families and scope

The CSS Hamming code here has three independent weight-nine checks per sector over F₃. The perfect [[10,6,3]]₃ qutrit Hamming code has a non-CSS description over F₉. [Nonbinary stabilizer formalism](https://arxiv.org/abs/quant-ph/0005008)

PG(2,3) and Golay admit transversal qutrit Clifford operations. The Eastin–Knill theorem rules out a universal transversal encoded gate set for codes that detect arbitrary single-subsystem errors. [Eastin and Knill](https://arxiv.org/abs/0811.4262)

Version 0.1 uses one adaptive confirmation round (temporal depth parameter 2). Golay and Surface d=5 show slopes near two over the measured interval. The v0.2 roadmap targets a space-time detector error model and ternary ACR-BP and BP-OSD decoding to investigate whether additional syndrome history gives cubic scaling. Other planned studies include F₅ and F₇ arithmetic and magic-state distillation on PG(2,3) and Golay.
