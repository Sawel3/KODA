"""Golomb / exponential Golomb decoder.

Usage:
  koda-decode <input> <output.pgm> [--numba]

Everything needed for decoding (code, parameter, mode, predictor, offset,
symbol count, PGM header) is stored in the compressed file.
"""

import argparse
import sys
import time
from pathlib import Path

from koda.codes import decode
from koda.container import Header
from koda.pgm import shape_from_header
from koda.preprocessing import restore


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Golomb and exponential Golomb decoder")
    ap.add_argument("input", type=Path, help="compressed file")
    ap.add_argument("output", type=Path, help="restored PGM file")
    ap.add_argument(
        "--numba", action="store_true", help="decode with numba-compiled loops (must be installed)"
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    try:
        data = args.input.read_bytes()
        header, pos = Header.from_bytes(data)
        sequence = decode(
            data[pos:], header.n_symbols, header.code, header.param, use_numba=args.numba
        )
        height, width = shape_from_header(header.pgm_header, header.n_symbols)
        if height * width != header.n_symbols:
            raise ValueError("symbol count does not match image dimensions")
        pixels = restore(
            sequence,
            header.mode,
            header.predictor,
            header.offset,
            height,
            width,
            use_numba=args.numba,
        )
        args.output.write_bytes(header.pgm_header + pixels.tobytes())
    except (OSError, ValueError, RuntimeError) as e:
        print(f"decoder: error: {e}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - t0
    print(
        f"symbols={header.n_symbols} code={header.code.name.lower()} param={header.param} "
        f"mode={header.mode.name.lower()} time={elapsed:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
