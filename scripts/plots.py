"""Report figures based on docs/results/results.csv and summary.csv.

Usage:
  uv run scripts/plots.py [--histograms]

Creates in docs/figures:
  L_<file>_<config>.png   mean bit length as a function of m and k, with entropy
  summary_<group>.png     redundancy L - H of the best parameters for all files
  hist_*.png              histograms of raw and coded data (with --histograms)
"""

import argparse
import sys
from pathlib import Path
from typing import cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from koda.analysis import describe_file, plot_histograms
from koda.preprocessing import Mode, Predictor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"
COLORS = {"golomb": "#4C72B0", "rice": "#55A868", "expgolomb": "#DD8452", "entropy": "#333333"}


def config_label(mode: str, predictor: str) -> str:
    return f"{mode}_{predictor}" if mode == "diff" else mode


def parameter_plots(df: pd.DataFrame, out_dir: Path) -> None:
    for key, g in df.groupby(["file", "mode", "predictor"]):
        file, mode, predictor = map(str, cast(tuple, key))
        h = g["H_coded"].iloc[0]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)

        gg = g[(g["code"] == "golomb") & (g["auto"] == 0)].sort_values("param")
        ax1.plot(gg["param"], gg["L_no_header"], color=COLORS["golomb"], lw=1.5, label="Golomb")
        rice = gg[(gg["param"] & (gg["param"] - 1)) == 0]
        ax1.plot(rice["param"], rice["L_no_header"], "o", color=COLORS["rice"], ms=5,
                 label="Rice (m = 2^k)")  # fmt: skip
        auto = g[(g["code"] == "golomb") & (g["auto"] == 1)]
        if len(auto):
            ax1.plot(auto["param"], auto["L_no_header"], "v", color="black", ms=8,
                     label=f"auto (m = {int(auto['param'].iloc[0])})")  # fmt: skip
        ax1.axhline(h, color=COLORS["entropy"], ls="--", lw=1, label=f"entropy {h:.3f}")
        ax1.set_xscale("log", base=2)
        ax1.set_xlabel("m")
        ax1.set_ylabel("mean length [bit/symbol]")
        ax1.set_title("Golomb code")
        ax1.legend(fontsize=8)

        ge = g[(g["code"] == "expgolomb") & (g["auto"] == 0)].sort_values("param")
        ax2.plot(ge["param"], ge["L_no_header"], "o-", color=COLORS["expgolomb"],
                 label="Exp-Golomb")  # fmt: skip
        auto = g[(g["code"] == "expgolomb") & (g["auto"] == 1)]
        if len(auto):
            ax2.plot(auto["param"], auto["L_no_header"], "v", color="black", ms=8,
                     label=f"auto (k = {int(auto['param'].iloc[0])})")  # fmt: skip
        ax2.axhline(h, color=COLORS["entropy"], ls="--", lw=1)
        ax2.set_xlabel("k")
        ax2.set_title("exponential Golomb code")
        ax2.legend(fontsize=8)

        # Y axis clipped to a sensible range (small m give very long codewords).
        best = min(
            gg["L_no_header"].min() if len(gg) else h,
            ge["L_no_header"].min() if len(ge) else h,
        )
        ax1.set_ylim(min(h, best) - 0.3, max(best + 3, h + 1))
        label = config_label(mode, predictor)
        fig.suptitle(f"{file} ({label})")
        fig.tight_layout()
        fig.savefig(out_dir / f"L_{Path(file).stem}_{label}.png", dpi=120)
        plt.close(fig)


def summary_plots(summary: pd.DataFrame, out_dir: Path) -> None:
    """Redundancy L - H of the best parameter of each code, for all files."""
    names = {
        "golomb": "Golomb (best m)",
        "rice": "Rice (best k)",
        "expgolomb": "Exp-Golomb (best k)",
    }
    for group, g in summary.groupby("group"):
        g = g.copy()
        g["label"] = [
            f"{Path(f).stem}\n{config_label(m, p)}"
            for f, m, p in zip(g["file"], g["mode"], g["predictor"], strict=True)
        ]
        labels = list(dict.fromkeys(g["label"]))
        x = np.arange(len(labels))
        width = 0.27
        fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(labels)), 4.2))
        for i, code in enumerate(["golomb", "rice", "expgolomb"]):
            values = []
            for lab in labels:
                r = g[(g["label"] == lab) & (g["code"] == code)]
                values.append(r["L_best"].iloc[0] - r["H_coded"].iloc[0] if len(r) else np.nan)
            ax.bar(x + (i - 1) * width, values, width, color=COLORS[code], label=names[code])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("redundancy L - H [bit/symbol]")
        ax.set_title(f"Loss relative to the entropy of the coded sequence: {group}")
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  frameon=False)  # fmt: skip
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"summary_{group}.png", dpi=120)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Result figures")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=FIGURES)
    ap.add_argument(
        "--histograms",
        action="store_true",
        help="also plot histograms (reads PGM files listed in the results)",
    )
    args = ap.parse_args(argv)

    matplotlib.use("Agg")
    df = pd.read_csv(args.results / "results.csv")
    summary = pd.read_csv(args.results / "summary.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    parameter_plots(df, args.out)
    summary_plots(summary, args.out)
    if args.histograms:
        for key, _ in df.groupby(["file", "mode", "predictor"]):
            file, mode, predictor = map(str, cast(tuple, key))
            path = next(DATA.glob(f"*/{file}"), None)
            if path is None:
                print(f"File {file} not found in {DATA}, skipping histogram.")
                continue
            pred = Predictor.LEFT if predictor == "-" else Predictor[predictor.upper()]
            plot_histograms(describe_file(path, Mode[mode.upper()], pred), args.out)
    print(f"Figures saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
