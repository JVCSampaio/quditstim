#!/usr/bin/env python3
"""Generates a publication-ready SVG/PNG log-log benchmark chart from bench_results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="benchmarks/bench_results.json")
    ap.add_argument("--output", default="benchmarks/quditstim_v01_benchmark.png")
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    ps = np.array([3e-4, 6e-4, 1e-3, 2e-3])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]
    markers = ["o", "s", "^", "D", "v"]

    for idx, c in enumerate(data["codes"]):
        ys = np.array([c["p3e4"], c["p6e4"], c["p1e3"], c["p2e3"]])
        label = f'{c["name"]} (α={c["alpha"]:.2f})'
        ax1.loglog(ps, ys, marker=markers[idx % len(markers)], lw=2.0, ms=6,
                   color=colors[idx % len(colors)], label=label)

    # Physical reference line p_L = p
    ax1.loglog(ps, ps, "k--", lw=1.2, alpha=0.65, label="Physical qutrit (p_L = p)")
    ax1.set_title("Multi-Round Circuit-Level Recovery Failure (2 FT Cycles, TargetedBare)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Physical gate / prep / meas error rate p")
    ax1.set_ylabel("Recovery failure rate p_L (2 cycles)")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(fontsize=8.2, loc="upper left", frameon=True)

    # Right panel: Peak 1-cycle & 2-cycle throughput (Mshots/s)
    names = [c["name"].split(" ")[0] + "\n" + c["name"].split(" ")[-1] for c in data["codes"]]
    m2 = [c["mshots_2cyc"] for c in data["codes"]]
    m1 = [c["mshots_1cyc"] for c in data["codes"]]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax2.bar(x - w / 2, m2, width=w, color="#2b5c8f", label="2 FT cycles (TargetedBare)")
    b2 = ax2.bar(x + w / 2, m1, width=w, color="#48a999", label="1 FT cycle (peak)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.5)
    ymax = max(max(m1), max(m2), 10.0)
    ax2.set_ylim(0, ymax * 1.28)
    ax2.set_ylabel("Throughput (Million shots / sec)")
    ax2.set_title(f'QuditStim v0.1 Throughput ({data["simd"]}, {data["threads"]} threads)', fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=160)
    print(f"[OK] Saved benchmark chart to {out_p}")


if __name__ == "__main__":
    main()
