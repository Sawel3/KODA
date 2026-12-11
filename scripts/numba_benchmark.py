"""Encoding and decoding times with and without numba.

Usage:
  uv run scripts/numba_benchmark.py                 # all test files
  uv run scripts/numba_benchmark.py --repeats 7 --files data/images/lena.pgm

Two things are measured:
  1. In-process (median of N repeats, file reading excluded):
     - encoding (the encoder does not use numba; same NumPy code in both variants),
     - decoding = reading the bit stream + restoring pixels,
       separately without and with numba (after warm-up, i.e. without compile time).
  2. The whole koda-decode process run from the command line (median of N),
     without and with --numba; this includes Python start-up and the numba
     import, i.e. the time actually seen in scripts/experiments.py.
One-off numba compile time (or cache load time) is reported separately.

Output: a table on screen and docs/results/numba_times.csv.
"""

import argparse
import csv
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from koda._jit import jit_functions, numba_available
from koda.analysis import config_name, default_mode
from koda.codes import Code, decode, encode
from koda.container import Header
from koda.parameters import auto_param
from koda.pgm import read_pgm
from koda.preprocessing import Mode, Predictor, prepare, restore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "docs" / "results"


def median_time(f: Callable[[], Any], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def encode_all(
    pixels: np.ndarray, mode: Mode, predictor: Predictor, code: Code, param: int
) -> tuple[bytes, int]:
    sequence, _ = prepare(pixels, mode, predictor)
    return encode(sequence, code, param)


def decode_all(stream: bytes, header: Header, height: int, width: int, use_numba: bool):
    sequence = decode(stream, header.n_symbols, header.code, header.param, use_numba=use_numba)
    return restore(sequence, header.mode, header.predictor, header.offset, height, width, use_numba)


def warm_up_numba() -> float:
    t0 = time.perf_counter()
    jit_functions()
    # first call of each function = compilation or loading from cache
    for code, param in ((Code.GOLOMB, 3), (Code.EXPGOLOMB, 1)):
        s, _ = encode(np.arange(50), code, param)
        decode(s, 50, code, param, use_numba=True)
    restore(np.zeros(16, np.int64), Mode.DIFF, Predictor.MED, 0, 4, 4, use_numba=True)
    return time.perf_counter() - t0


def fmt(t: float | None) -> str:
    return f"{1000 * t:.1f}" if t is not None else "-"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Encoding and decoding times without/with numba")
    ap.add_argument("--files", nargs="*", type=Path, default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-processes", action="store_true",
                    help="skip timing the whole koda-decode process")  # fmt: skip
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args(argv)

    files = args.files or sorted(DATA.glob("*/*.pgm"))
    if not files:
        print("No test files (pass --files).", file=sys.stderr)
        return 1
    has_numba = numba_available()
    if has_numba:
        print(f"numba import and compilation (or cache load): {warm_up_numba():.2f} s")
    else:
        print("numba is not installed: timing only the variant without numba "
              "(uv sync --extra numba, then run again).")  # fmt: skip

    rows: list[dict[str, str | int]] = []
    print(
        f"{'file':16s} {'config':10s} {'code':9s} {'param':>5s} {'enc[ms]':>8s} "
        f"{'dec[ms]':>8s} {'dec.numba[ms]':>13s} {'x':>5s} "
        f"{'proc[ms]':>9s} {'proc.numba[ms]':>14s}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for path in files:
            mode = default_mode(path)
            predictors = (Predictor.LEFT, Predictor.MED) if mode == Mode.DIFF else (Predictor.LEFT,)
            image = read_pgm(path)
            height, width = image.pixels.shape
            for predictor in predictors:
                sequence, offset = prepare(image.pixels, mode, predictor)
                for code in Code:
                    param = auto_param(code, sequence)

                    t_enc = median_time(
                        partial(encode_all, image.pixels, mode, predictor, code, param),
                        args.repeats,
                    )
                    stream, _ = encode(sequence, code, param)
                    header = Header(
                        code, param, mode, predictor, offset, sequence.size, image.header
                    )
                    dec = partial(decode_all, stream, header, height, width, False)
                    dec_nb = partial(decode_all, stream, header, height, width, True)

                    assert np.array_equal(dec(), image.pixels)
                    t_dec = median_time(dec, args.repeats)
                    t_dec_nb = None
                    if has_numba:
                        assert np.array_equal(dec_nb(), image.pixels)
                        t_dec_nb = median_time(dec_nb, args.repeats)

                    t_proc = t_proc_nb = None
                    if not args.no_processes:
                        compressed = tmp_dir / "x.kgl"
                        compressed.write_bytes(header.to_bytes() + stream)
                        cmd = [sys.executable, "-m", "koda.decoder", compressed, tmp_dir / "x.pgm"]
                        run = partial(subprocess.run, check=True, capture_output=True)
                        t_proc = median_time(partial(run, cmd), args.repeats)
                        if has_numba:
                            t_proc_nb = median_time(partial(run, [*cmd, "--numba"]), args.repeats)

                    config = config_name(mode, predictor)
                    speedup = f"{t_dec / t_dec_nb:.1f}" if t_dec_nb else "-"
                    print(
                        f"{path.name:16s} {config:10s} {code.name.lower():9s} {param:5d} "
                        f"{fmt(t_enc):>8s} {fmt(t_dec):>8s} {fmt(t_dec_nb):>13s} "
                        f"{speedup:>5s} {fmt(t_proc):>9s} {fmt(t_proc_nb):>14s}"
                    )
                    rows.append({
                        "file": path.name, "config": config, "code": code.name.lower(),
                        "param": param, "encode_ms": fmt(t_enc),
                        "decode_ms": fmt(t_dec), "decode_numba_ms": fmt(t_dec_nb),
                        "speedup": speedup,
                        "decoder_process_ms": fmt(t_proc),
                        "decoder_process_numba_ms": fmt(t_proc_nb),
                    })  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "numba_times.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def mean_of(key: str) -> str:
        values = [float(r[key]) for r in rows if r[key] != "-"]
        return f"{statistics.mean(values):.1f} ms" if values else "-"

    print("\nMean per 512 x 512 file:")
    print(f"  encoding (no numba in either variant): {mean_of('encode_ms')}")
    print(f"  decoding without numba: {mean_of('decode_ms')}, "
          f"with numba: {mean_of('decode_numba_ms')}")  # fmt: skip
    if not args.no_processes:
        print(f"  whole koda-decode process without numba: {mean_of('decoder_process_ms')}, "
              f"with --numba: {mean_of('decoder_process_numba_ms')}")  # fmt: skip
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
