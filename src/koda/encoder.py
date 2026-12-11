"""Golomb / exponential Golomb encoder.

Usage:
  koda-encode <input.pgm> <output> --code golomb|expgolomb --param <m or k>|auto
              --mode raw|center|diff [--predictor left|med] [--offset <c>]

Prints a single key=value result line to stdout (parsed by scripts/experiments.py).
"""

import argparse
import sys
import time
from pathlib import Path

from koda.codes import Code, encode
from koda.container import HEADER_SIZE, Header
from koda.parameters import auto_param
from koda.pgm import read_pgm
from koda.preprocessing import Mode, Predictor, prepare


def choices(enum: type[Code] | type[Mode] | type[Predictor]) -> list[str]:
    return [e.name.lower() for e in enum]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Golomb and exponential Golomb encoder")
    ap.add_argument("input", type=Path, help="input file (PGM P5, 8 bits)")
    ap.add_argument("output", type=Path, help="compressed file")
    ap.add_argument("--code", choices=choices(Code), required=True)
    ap.add_argument("--param", required=True, help="m (Golomb) or k (Exp-Golomb), or 'auto'")
    ap.add_argument("--mode", choices=choices(Mode), default="raw")
    ap.add_argument(
        "--predictor", choices=choices(Predictor), default="left", help="predictor for diff mode"
    )
    ap.add_argument(
        "--offset",
        type=int,
        default=None,
        help="offset for raw/center modes (default: minimum / mean)",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    try:
        image = read_pgm(args.input)
        code, mode = Code[args.code.upper()], Mode[args.mode.upper()]
        predictor = Predictor[args.predictor.upper()] if mode == Mode.DIFF else Predictor.LEFT
        sequence, offset = prepare(image.pixels, mode, predictor, args.offset)
        param = auto_param(code, sequence) if args.param == "auto" else int(args.param)
        stream, bits = encode(sequence, code, param)
        header = Header(code, param, mode, predictor, offset, int(sequence.size), image.header)
        args.output.write_bytes(header.to_bytes() + stream)
    except (OSError, ValueError) as e:
        print(f"encoder: error: {e}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - t0

    output_bytes = HEADER_SIZE + len(image.header) + len(stream)
    print(
        f"symbols={sequence.size} bits={bits} param={param} code={args.code} mode={args.mode} "
        f"predictor={args.predictor if mode == Mode.DIFF else '-'} offset={offset} "
        f"output_bytes={output_bytes} time={elapsed:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
