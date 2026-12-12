#!/usr/bin/env python3
"""
quditstim.py — Python API for QuditStim v0.1 (C++20 AVX2 256-way F_3 Pauli-Frame Engine)

Usage:
    python python/quditstim.py                  # Runs full reproducible v0.1 benchmark suite
    python python/quditstim.py --shots 4096000  # Custom shot budget per point
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import math
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np


class _SimOutC(ctypes.Structure):
    _fields_ = [
        ("shots", ctypes.c_uint64),
        ("fails_corr", ctypes.c_uint64),
        ("acc_ps", ctypes.c_uint64),
        ("fails_ps", ctypes.c_uint64),
        ("seconds", ctypes.c_double),
        ("audit_unf_z", ctypes.c_int),
        ("audit_col_z", ctypes.c_int),
        ("audit_unf_x", ctypes.c_int),
        ("audit_col_x", ctypes.c_int),
        ("has_avx2", ctypes.c_int),
    ]


@dataclass
class SimResult:
    code_name: str
    p: float
    cycles: int
    shots: int
    fails_corr: int
    acc_ps: int
    fails_ps: int
    seconds: float
    audit_unf_z: int
    audit_col_z: int
    audit_unf_x: int
    audit_col_x: int
    has_avx2: bool

    @property
    def p_L_corr(self) -> float:
        return self.fails_corr / max(self.shots, 1)

    @property
    def p_L_ps(self) -> float:
        return (self.fails_ps / self.acc_ps) if self.acc_ps > 0 else 0.0

    @property
    def accept_pct(self) -> float:
        return 100.0 * self.acc_ps / max(self.shots, 1)

    @property
    def mshots_per_sec(self) -> float:
        return (self.shots / 1e6) / max(self.seconds, 1e-9)

    @property
    def audit_passed(self) -> bool:
        return (self.audit_unf_z + self.audit_col_z + self.audit_unf_x + self.audit_col_x) == 0


BUILTIN_CODES: Dict[str, int] = {
    "pg23": 0,        # PG(2,3) [[13, 1, 4]]_3  (1 flag, interleaved CSUMs)
    "golay": 1,       # Golay   [[11, 1, 5]]_3  (1 flag, d=5)
    "hamming": 2,     # Hamming [[13, 7, 3]]_3  (2 flags, rate 7/13)
    "surface_d3": 3,  # Surface [[9, 1, 3]]_3   (0 flags, anti-hook N/Z)
    "surface_d5": 4,  # Surface [[25, 1, 5]]_3  (0 flags, anti-hook N/Z)
}

CONFIRM_MODES: Dict[str, int] = {
    "full_bare": 0,
    "targeted_bare": 1,
    "targeted_flagged": 2,
}


def _load_library(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    if lib_path is None:
        here = Path(__file__).resolve().parent
        root = here.parent
        env_path = os.environ.get("QUDITSTIM_LIB")
        search_dirs = [here, root, root / "build"]
        names = (
            ["quditstim.dll", "libquditstim.dll"]
            if platform.system() == "Windows"
            else ["libquditstim.so", "libquditstim.dylib"]
        )
        candidates = [Path(env_path)] if env_path else []
        spec = importlib.util.find_spec("_quditstim_native")
        if spec and spec.origin and Path(spec.origin).resolve().parent == here:
            candidates.append(Path(spec.origin))
        candidates.extend([
            d / nm for d in search_dirs for nm in names
        ])
        for cand in candidates:
            if cand.exists():
                lib_path = cand
                break
        if lib_path is None:
            raise FileNotFoundError(
                "Native QuditStim library not found. Build it via ./build_quditstim.ps1 (Windows) or make (Linux)."
            )

    if platform.system() == "Windows" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(lib_path.resolve().parent))

    lib = ctypes.CDLL(str(lib_path))
    lib.qs_self_test_f3_arithmetic.argtypes = []
    lib.qs_self_test_f3_arithmetic.restype = ctypes.c_int

    lib.qs_create_builtin.argtypes = [ctypes.c_int]
    lib.qs_create_builtin.restype = ctypes.c_int

    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.qs_create_custom_css.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32p, i32p, i32p, i32p, ctypes.c_int, ctypes.c_int,
    ]
    lib.qs_create_custom_css.restype = ctypes.c_int

    lib.qs_run_sim.argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(_SimOutC),
    ]
    lib.qs_run_sim.restype = None
    return lib


def self_test_f3_arithmetic(lib_path: Optional[Path] = None) -> bool:
    return _load_library(lib_path).qs_self_test_f3_arithmetic() == 0


class QuditCode:
    """Handle to a compiled F_3 CSS code + Flag-FT decoder inside QuditStim."""

    def __init__(self, code_id: int, name: str, lib: ctypes.CDLL):
        self._id = code_id
        self.name = name
        self._lib = lib

    @classmethod
    def builtin(cls, key: str, lib_path: Optional[Path] = None) -> "QuditCode":
        if key not in BUILTIN_CODES:
            raise ValueError(f"Unknown builtin '{key}'. Valid: {list(BUILTIN_CODES)}")
        lib = _load_library(lib_path)
        cid = lib.qs_create_builtin(BUILTIN_CODES[key])
        if cid < 0:
            raise RuntimeError(f"Failed to construct builtin code '{key}'")
        return cls(cid, key, lib)

    @classmethod
    def from_css_matrices(
        cls,
        Hz: np.ndarray,
        Hx: np.ndarray,
        Lx: np.ndarray,
        Lz: np.ndarray,
        d: int = 3,
        n_flags: int = 1,
        auto_optimize: bool = True,
        name: str = "custom_css",
        lib_path: Optional[Path] = None,
    ) -> "QuditCode":
        Hz_a = np.ascontiguousarray(Hz, dtype=np.int32) % 3
        Hx_a = np.ascontiguousarray(Hx, dtype=np.int32) % 3
        Lx_a = np.ascontiguousarray(Lx, dtype=np.int32) % 3
        Lz_a = np.ascontiguousarray(Lz, dtype=np.int32) % 3
        mz, n = Hz_a.shape
        mx, n2 = Hx_a.shape
        k, n3 = Lx_a.shape
        if not (n == n2 == n3 and Lz_a.shape == (k, n)):
            raise ValueError("Incompatible CSS matrix shapes")
        if not np.all(((Hx_a @ Hz_a.T) % 3) == 0):
            raise ValueError("CSS commutativity Hx @ Hz^T == 0 (mod 3) violated")

        lib = _load_library(lib_path)
        i32p = ctypes.POINTER(ctypes.c_int32)
        cid = lib.qs_create_custom_css(
            n, mz, mx, k, d,
            Hz_a.ctypes.data_as(i32p), Hx_a.ctypes.data_as(i32p),
            Lx_a.ctypes.data_as(i32p), Lz_a.ctypes.data_as(i32p),
            int(n_flags), int(bool(auto_optimize)),
        )
        return cls(cid, name, lib)

    def simulate(
        self,
        p: float,
        cycles: int = 2,
        shots: int = 4_096_000,
        confirm_mode: str = "targeted_bare",
        threads: int = 0,
        seed: int = 20261209,
    ) -> SimResult:
        """Simulate batches of 256 shots. The returned count includes padding."""
        if not 0 <= p <= 1 or cycles < 1 or shots < 1 or threads < 0:
            raise ValueError("Require 0 <= p <= 1, positive cycles and shots, and threads >= 0")
        if confirm_mode not in CONFIRM_MODES:
            raise ValueError(f"Unknown confirm_mode '{confirm_mode}'. Valid: {list(CONFIRM_MODES)}")
        out = _SimOutC()
        self._lib.qs_run_sim(
            self._id, float(p), int(cycles), int(shots),
            CONFIRM_MODES[confirm_mode], int(threads), int(seed), ctypes.byref(out),
        )
        return SimResult(
            code_name=self.name, p=p, cycles=cycles,
            shots=int(out.shots), fails_corr=int(out.fails_corr),
            acc_ps=int(out.acc_ps), fails_ps=int(out.fails_ps),
            seconds=float(out.seconds),
            audit_unf_z=int(out.audit_unf_z), audit_col_z=int(out.audit_col_z),
            audit_unf_x=int(out.audit_unf_x), audit_col_x=int(out.audit_col_x),
            has_avx2=bool(out.has_avx2),
        )


def run_reproducible_suite(shots: int = 4_096_000, threads: int = 0) -> None:
    assert self_test_f3_arithmetic(), "F_3 arithmetic self-test failed!"
    print("=" * 98)
    print(f"QuditStim v0.1 Python API — Reproducible Multi-Round Benchmark (shots={shots:,}/pt)")
    print("=" * 98)
    print(f"  {'Code':<14} | {'Audit':<6} | {'p=3e-4 p_L':>10} | {'p=1e-3 p_L':>10} | {'alpha':>5} | {'PS @1e-3 (fail/acc, %)':<26} | {'Mshots/s':>8}")
    print("  " + "-" * 94)
    for key in ("pg23", "golay", "hamming", "surface_d3", "surface_d5"):
        code = QuditCode.builtin(key)
        r1 = code.simulate(p=3e-4, cycles=2, shots=shots, confirm_mode="targeted_bare", threads=threads, seed=101)
        r2 = code.simulate(p=1e-3, cycles=2, shots=shots, confirm_mode="targeted_bare", threads=threads, seed=202)
        alpha = math.log(max(r2.p_L_corr, 1e-12) / max(r1.p_L_corr, 1e-12)) / math.log(1e-3 / 3e-4)
        ps_str = f"{r2.fails_ps}/{r2.acc_ps} ({r2.accept_pct:.1f}%)"
        print(
            f"  {key:<14} | {'PASS' if r1.audit_passed else 'FAIL':<6} | "
            f"{r1.p_L_corr:>10.2e} | {r2.p_L_corr:>10.2e} | {alpha:>5.2f} | "
            f"{ps_str:<26} | {r1.mshots_per_sec:>8.1f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="QuditStim v0.1 Python Runner")
    ap.add_argument("--shots", type=int, default=4_096_000)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    run_reproducible_suite(shots=args.shots, threads=args.threads)


if __name__ == "__main__":
    main()
