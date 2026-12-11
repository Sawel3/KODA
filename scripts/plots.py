"""Report figures based on docs/results/*.csv.

Usage:
  uv run scripts/plots.py [--histograms]

Creates in docs/figures:
  L_<file>_<config>.png       mean bit length as a function of m and k, with entropy
  redundancy_<group>.png      redundancy L - H of the best parameters for all files
  compression_ratio.png       compression ratio of the best parameters (below 1 = expansion)
  auto_vs_best.png            extra bits of the auto parameter versus exhaustive search
  prediction_gain.png         image entropy before and after prediction
  model_vs_measured.png       measured length versus the geometric model
  lossless_check.png          SHA-256 verification: restored == original, per configuration
  numba_times.png             decoding time without and with numba (if numba_times.csv exists)
  hist_*.png                  histograms of raw and coded data (with --histograms)
"""

import argparse
import sys
from pathlib import Path
from typing import cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from koda.analysis import describe_file, plot_histograms
from koda.preprocessing import Mode, Predictor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"

# Categorical slots in fixed order; a code keeps its colour in every figure.
COLORS = {"golomb": "#2a78d6", "rice": "#eb6834", "expgolomb": "#1baf7a"}
NAMES = {"golomb": "Golomb", "rice": "Rice (m = 2^k)", "expgolomb": "Exp-Golomb"}
NEUTRAL = "#8a8984"  # entropy / reference lines and non-code series
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
GOOD = "#008300"
CRITICAL = "#e34948"


def setup_style() -> None:
    matplotlib.use("Agg")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })  # fmt: skip


def config_label(mode: str, predictor: str) -> str:
    return f"{mode}_{predictor}" if mode == "diff" else mode


def row_label(file: str, mode: str, predictor: str) -> str:
    stem = Path(file).stem
    return f"{stem} ({predictor})" if mode == "diff" else stem


def save(fig: Figure, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


def grouped_bars(
    ax: Axes, labels: list[str], series: dict[str, list[float]], colors: dict[str, str]
) -> None:
    """Horizontal grouped bars, one group per label, with a gap between bars."""
    y = np.arange(len(labels))
    height = 0.8 / len(series)
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * height
        ax.barh(y + offset, values, height, color=colors[name], label=name,
                edgecolor="white", linewidth=1)  # fmt: skip
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------------------
# Per-configuration parameter sweeps
# ---------------------------------------------------------------------------


def parameter_plots(df: pd.DataFrame, out_dir: Path) -> None:
    for key, g in df.groupby(["file", "mode", "predictor"]):
        file, mode, predictor = map(str, cast(tuple, key))
        h = g["H_coded"].iloc[0]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)

        gg = g[(g["code"] == "golomb") & (g["auto"] == 0)].sort_values("param")
        ax1.plot(gg["param"], gg["L_no_header"], color=COLORS["golomb"], label="Golomb")
        rice = gg[(gg["param"] & (gg["param"] - 1)) == 0]
        ax1.plot(rice["param"], rice["L_no_header"], "o", color=COLORS["rice"], ms=6,
                 mec="white", mew=1.5, label=NAMES["rice"])  # fmt: skip
        auto = g[(g["code"] == "golomb") & (g["auto"] == 1)]
        if len(auto):
            ax1.plot(auto["param"], auto["L_no_header"], "v", color=TEXT, ms=8,
                     label=f"auto (m = {int(auto['param'].iloc[0])})")  # fmt: skip
        ax1.axhline(h, color=NEUTRAL, ls="--", lw=1.2, label=f"entropy {h:.3f}")
        ax1.set_xscale("log", base=2)
        ax1.set_xlabel("m")
        ax1.set_ylabel("mean length [bit/symbol]")
        ax1.set_title("Golomb code")
        ax1.legend()

        ge = g[(g["code"] == "expgolomb") & (g["auto"] == 0)].sort_values("param")
        ax2.plot(ge["param"], ge["L_no_header"], "o-", color=COLORS["expgolomb"], ms=6,
                 mec="white", mew=1.5, label="Exp-Golomb")  # fmt: skip
        auto = g[(g["code"] == "expgolomb") & (g["auto"] == 1)]
        if len(auto):
            ax2.plot(auto["param"], auto["L_no_header"], "v", color=TEXT, ms=8,
                     label=f"auto (k = {int(auto['param'].iloc[0])})")  # fmt: skip
        ax2.axhline(h, color=NEUTRAL, ls="--", lw=1.2)
        ax2.set_xlabel("k")
        ax2.set_title("Exponential Golomb code")
        ax2.legend()

        # Y axis clipped to a sensible range (small m give very long codewords).
        best = min(
            gg["L_no_header"].min() if len(gg) else h,
            ge["L_no_header"].min() if len(ge) else h,
        )
        ax1.set_ylim(min(h, best) - 0.3, max(best + 3, h + 1))
        label = config_label(mode, predictor)
        fig.suptitle(f"{file} ({label})", color=TEXT)
        fig.tight_layout()
        save(fig, out_dir / f"L_{Path(file).stem}_{label}.png")


# ---------------------------------------------------------------------------
# Summaries over all files
# ---------------------------------------------------------------------------


def summary_table(summary: pd.DataFrame, value: str) -> tuple[list[str], dict[str, list[float]]]:
    """Rows = (file, config) labels, series = codes present in the frame."""
    summary = summary.assign(
        label=[
            row_label(f, m, p)
            for f, m, p in zip(summary["file"], summary["mode"], summary["predictor"], strict=True)
        ]
    )
    labels = list(dict.fromkeys(summary["label"]))
    series = {}
    for code in ("golomb", "rice", "expgolomb"):
        s = summary[summary["code"] == code].set_index("label")[value]
        if len(s):
            series[NAMES[code]] = [float(s.get(lab, np.nan)) for lab in labels]
    return labels, series


def code_colors() -> dict[str, str]:
    return {NAMES[c]: COLORS[c] for c in COLORS}


def redundancy_plots(summary: pd.DataFrame, out_dir: Path) -> None:
    """Redundancy L - H of the best parameter of each code, for all files."""
    for group, g in summary.groupby("group"):
        g = g.assign(redundancy=g["L_best"] - g["H_coded"])
        labels, series = summary_table(g, "redundancy")
        fig, ax = plt.subplots(figsize=(7, 0.42 * len(labels) + 1.4))
        grouped_bars(ax, labels, series, code_colors())
        ax.set_xlabel("redundancy L - H [bit/symbol], best parameter")
        ax.set_title(f"Loss relative to the entropy of the coded sequence: {group}s")
        ax.legend(loc="lower right")
        save(fig, out_dir / f"redundancy_{group}.png")


def compression_ratio_plot(summary: pd.DataFrame, out_dir: Path) -> None:
    labels, series = summary_table(summary, "compression_ratio")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(labels) + 1.4))
    grouped_bars(ax, labels, series, code_colors())
    ax.axvline(1, color=TEXT, lw=1)
    ax.set_xlabel("compression ratio = input size / output size (best parameter); 1 = no gain")
    ax.set_title("Compression ratio")
    ax.legend(loc="lower right")
    save(fig, out_dir / "compression_ratio.png")


def auto_vs_best_plot(summary: pd.DataFrame, out_dir: Path) -> None:
    """How many bits per symbol the mean-based rule loses against exhaustive search."""
    s = summary[summary["code"].isin(["golomb", "expgolomb"])].copy()
    s["extra"] = pd.to_numeric(s["L_auto"]) - s["L_best"]
    labels, series = summary_table(s, "extra")
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(labels) + 1.4))
    grouped_bars(ax, labels, series, code_colors())
    ax.set_xlabel("L(auto) - L(best) [bit/symbol]")
    ax.set_title("Auto parameter versus exhaustive search")
    ax.legend(loc="lower right")
    save(fig, out_dir / "auto_vs_best.png")


def prediction_gain_plot(summary: pd.DataFrame, out_dir: Path) -> None:
    """Image entropy before prediction and of the prediction error (left, MED),
    with the best achieved code length for MED."""
    img = summary[summary["group"] == "image"]
    files = list(dict.fromkeys(img["file"]))

    def pick(predictor: str, column: str, code: str = "golomb") -> list[float]:
        rows = img[(img["predictor"] == predictor) & (img["code"] == code)].set_index("file")
        return [float(rows.loc[f, column]) for f in files]

    best_med = [
        min(a, b)
        for a, b in zip(pick("med", "L_best"), pick("med", "L_best", "expgolomb"), strict=True)
    ]
    series = {
        "H raw image": pick("med", "H_raw"),
        "H prediction error, left": pick("left", "H_coded"),
        "H prediction error, MED": pick("med", "H_coded"),
    }
    colors = {
        "H raw image": NEUTRAL,
        "H prediction error, left": "#6250d6",
        "H prediction error, MED": "#e87ba4",
    }
    fig, ax = plt.subplots(figsize=(7, 4.4))
    grouped_bars(ax, [Path(f).stem for f in files], series, colors)
    y = np.arange(len(files)) + 0.8 / 3
    ax.plot(best_med, y, "|", color=TEXT, ms=12, mew=2, label="best code length, MED")
    ax.set_xlabel("bit/symbol")
    ax.set_xlim(0, 8.5)
    ax.set_title("Prediction gain on test images")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    save(fig, out_dir / "prediction_gain.png")


def model_vs_measured_plot(df: pd.DataFrame, out_dir: Path) -> None:
    """Measured mean length versus the expected length under a geometric model
    with the same mean, for the auto parameter of every configuration."""
    auto = df[df["auto"] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, (group, g) in zip(axes, auto.groupby("group"), strict=True):
        for code in ("golomb", "expgolomb"):
            c = g[g["code"] == code]
            ax.plot(c["L_geom_model"], c["L_no_header"], "o", color=COLORS[code], ms=8,
                    mec="white", mew=1.5, label=NAMES[code])  # fmt: skip
        lo, hi = 1.5, 9.5
        ax.plot([lo, hi], [lo, hi], color=NEUTRAL, ls="--", lw=1.2, label="measured = model")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("expected length, geometric model [bit/symbol]")
        ax.set_title(f"{group}s")
        ax.legend(loc="upper left")
    axes[0].set_ylabel("measured length [bit/symbol]")
    fig.suptitle("Agreement with theory (auto parameter)", color=TEXT)
    fig.tight_layout()
    save(fig, out_dir / "model_vs_measured.png")


def lossless_plot(df: pd.DataFrame, out_dir: Path) -> None:
    """Restored file == original (SHA-256) for every measured parameter value."""
    df = df.assign(row=[row_label(f, m, p) for f, m, p in
                        zip(df["file"], df["mode"], df["predictor"], strict=True)])  # fmt: skip
    rows = list(dict.fromkeys(df["row"]))
    codes = ["golomb", "expgolomb"]
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(rows) + 1.4))
    ax.grid(False)
    for i, r in enumerate(rows):
        for j, code in enumerate(codes):
            g = df[(df["row"] == r) & (df["code"] == code)]
            ok, total = int(g["lossless"].sum()), len(g)
            color = GOOD if ok == total else CRITICAL
            ax.add_patch(Rectangle((j + 0.03, i + 0.06), 0.94, 0.88, color=color, alpha=0.15))
            mark = "pass" if ok == total else "FAIL"
            ax.text(j + 0.5, i + 0.5, f"{mark}  {ok}/{total}", ha="center", va="center",
                    color=TEXT, fontsize=8)  # fmt: skip
    ax.set_xlim(0, len(codes))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(codes)) + 0.5, [NAMES[c] for c in codes])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)) + 0.5, rows)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    total_ok, total = int(df["lossless"].sum()), len(df)
    ax.set_title(f"Lossless check, SHA-256(restored) == SHA-256(original): {total_ok}/{total}",
                 pad=24)  # fmt: skip
    save(fig, out_dir / "lossless_check.png")


def numba_plot(times: pd.DataFrame, out_dir: Path) -> None:
    """Decoding time without and with numba, mean over both codes."""
    t = times.replace("-", np.nan)
    for c in ("decode_ms", "decode_numba_ms"):
        t[c] = pd.to_numeric(t[c])
    t["label"] = [
        f"{Path(f).stem} ({c.split('_')[1]})" if c.startswith("diff") else Path(f).stem
        for f, c in zip(t["file"], t["config"], strict=True)
    ]
    mean = t.groupby("label", sort=False)[["decode_ms", "decode_numba_ms"]].mean()
    y = np.arange(len(mean))
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(mean) + 1.4))
    # Dumbbell instead of bars: bar length is meaningless on a log axis.
    ax.hlines(y, mean["decode_numba_ms"], mean["decode_ms"], color=GRID, lw=2)
    ax.plot(mean["decode_ms"], y, "o", color=NEUTRAL, ms=8, mec="white", mew=1.5,
            label="without numba")  # fmt: skip
    ax.plot(mean["decode_numba_ms"], y, "o", color=COLORS["golomb"], ms=8, mec="white",
            mew=1.5, label="with numba")  # fmt: skip
    ax.set_yticks(y, [str(i) for i in mean.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xscale("log")
    speedup = (mean["decode_ms"] / mean["decode_numba_ms"]).median()
    ax.set_xlabel("decoding time [ms], in-process median, log scale")
    ax.set_title(f"Decoding time without and with numba (median speed-up {speedup:.0f}x)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    save(fig, out_dir / "numba_times.png")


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

    setup_style()
    df = pd.read_csv(args.results / "results.csv")
    summary = pd.read_csv(args.results / "summary.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    parameter_plots(df, args.out)
    redundancy_plots(summary, args.out)
    compression_ratio_plot(summary, args.out)
    auto_vs_best_plot(summary, args.out)
    prediction_gain_plot(summary, args.out)
    model_vs_measured_plot(df, args.out)
    lossless_plot(df, args.out)
    if (args.results / "numba_times.csv").exists():
        numba_plot(pd.read_csv(args.results / "numba_times.csv"), args.out)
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
