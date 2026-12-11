"""Input data analysis: entropy, auto parameters and expected lengths.

Usage:
  uv run scripts/analyze.py [<file.pgm> ...] [--mode raw|center|diff]
                            [--predictor left|med] [--histograms]

Without files, all PGM files in data/ are analysed.
"""

import argparse
import sys
from pathlib import Path

from koda.analysis import config_name, default_mode, describe_file, plot_histograms
from koda.codes import expgolomb_lengths, golomb_lengths
from koda.preprocessing import Mode, Predictor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "docs" / "figures"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Entropy and auto parameters of test files")
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument(
        "--mode",
        choices=[m.name.lower() for m in Mode],
        default=None,
        help="default: by file name (as in the measurement plan)",
    )
    ap.add_argument("--predictor", choices=[p.name.lower() for p in Predictor], default="left")
    ap.add_argument("--histograms", action="store_true", help=f"save histograms to {FIGURES}")
    args = ap.parse_args(argv)

    files = args.files or sorted(DATA.glob("*/*.pgm"))
    predictor = Predictor[args.predictor.upper()]
    print(
        f"{'file':18s} {'config':10s} {'H_raw':>7s} {'H_coded':>7s} {'mean':>8s} "
        f"{'m_auto':>6s} {'L(m_auto)':>9s} {'k_auto':>6s} {'L(k_auto)':>9s}"
    )
    for path in files:
        mode = Mode[args.mode.upper()] if args.mode else default_mode(path)
        s = describe_file(path, mode, predictor)
        lm = golomb_lengths(s.coded, s.m_auto).mean()
        lk = expgolomb_lengths(s.coded, s.k_auto).mean()
        print(
            f"{s.file:18s} {config_name(s.mode, s.predictor):10s} {s.entropy_raw:7.3f} "
            f"{s.entropy_coded:7.3f} {s.mean_coded:8.2f} {s.m_auto:6d} {lm:9.3f} "
            f"{s.k_auto:6d} {lk:9.3f}"
        )
        if args.histograms:
            plot_histograms(s, FIGURES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
