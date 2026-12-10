#!/usr/bin/env python3
"""Automated verification tests for QuditStim v0.1 (CI + local pre-publish gate)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from quditstim import BUILTIN_CODES, QuditCode, self_test_f3_arithmetic


def test_f3_bitsliced_arithmetic():
    assert self_test_f3_arithmetic(), "Bit-sliced F_3 add3/sub3 self-test failed!"
    print("[PASS] test_f3_bitsliced_arithmetic")


def test_zero_noise_and_audits():
    for key in BUILTIN_CODES:
        code = QuditCode.builtin(key)
        r0 = code.simulate(p=0.0, cycles=2, shots=4096, confirm_mode="targeted_bare", seed=42)
        assert r0.audit_passed, f"1-fault audit failed for {key}: {r0}"
        assert r0.fails_corr == 0, f"Non-zero failures at p=0 for {key}: {r0.fails_corr}"
        assert r0.acc_ps == r0.shots and r0.fails_ps == 0, f"Post-selection mismatch at p=0 for {key}"
    print("[PASS] test_zero_noise_and_audits (all 5 built-in codes)")


def test_quadratic_scaling_d_circ_ge_3():
    # Fast regression check that multi-round Flag-FT preserves alpha ~ 2.0
    for key in ("pg23", "golay", "surface_d3"):
        code = QuditCode.builtin(key)
        r1 = code.simulate(p=4e-4, cycles=2, shots=512_000, confirm_mode="targeted_bare", seed=11)
        r2 = code.simulate(p=1.2e-3, cycles=2, shots=512_000, confirm_mode="targeted_bare", seed=22)
        alpha = math.log(r2.p_L_corr / max(r1.p_L_corr, 1e-12)) / math.log(1.2e-3 / 4e-4)
        assert 1.75 <= alpha <= 2.35, f"Unexpected slope alpha={alpha:.2f} for {key}"
        assert r2.fails_ps == 0, f"Unexpected post-selection failure for {key} at 1.2e-3"
        print(f"  {key:<12}: alpha={alpha:.2f}, p_L(4e-4)={r1.p_L_corr:.2e}, p_L(1.2e-3)={r2.p_L_corr:.2e}, PS=0/{r2.acc_ps}")
    print("[PASS] test_quadratic_scaling_d_circ_ge_3")


def test_surface_d5_residual_syndrome():
    # Fixed stream includes 34 off-code shots missed by logical projection alone.
    result = QuditCode.builtin("surface_d5").simulate(
        p=1e-3, cycles=2, shots=65_536, threads=1, seed=304
    )
    assert result.fails_corr == 165, result
    assert (result.fails_ps, result.acc_ps) == (0, 50_759), result
    print("[PASS] test_surface_d5_residual_syndrome")


def test_custom_css_numpy_api():
    Hx3 = np.array([
        [1,2,0, 2,1,0, 0,0,0],
        [0,0,0, 0,1,2, 0,2,1],
        [0,0,0, 1,0,0, 2,0,0],
        [0,0,1, 0,0,2, 0,0,0],
    ], dtype=np.int32)
    Hz3 = np.array([
        [0,1,1, 0,1,1, 0,0,0],
        [0,0,0, 1,1,0, 1,1,0],
        [1,1,0, 0,0,0, 0,0,0],
        [0,0,0, 0,0,0, 0,1,1],
    ], dtype=np.int32)
    Lx3 = np.array([[1,2,1, 0,0,0, 0,0,0]], dtype=np.int32)
    Lz3 = np.array([[1,0,0, 1,0,0, 1,0,0]], dtype=np.int32)

    code = QuditCode.from_css_matrices(Hz3, Hx3, Lx3, Lz3, d=3, n_flags=1, name="custom_surf9")
    res = code.simulate(p=1e-3, cycles=2, shots=128_000, confirm_mode="targeted_bare", seed=7)
    assert res.audit_passed, "Custom CSS 1-fault audit failed"
    assert res.p_L_corr < 5e-3, f"Custom CSS p_L too high: {res.p_L_corr}"
    print(f"[PASS] test_custom_css_numpy_api (p_L={res.p_L_corr:.3e}, {res.mshots_per_sec:.1f} Mshots/s)")


if __name__ == "__main__":
    test_f3_bitsliced_arithmetic()
    test_zero_noise_and_audits()
    test_quadratic_scaling_d_circ_ge_3()
    test_custom_css_numpy_api()
    test_surface_d5_residual_syndrome()
    print("\nALL QUDITSTIM v0.1 TESTS PASSED!")
