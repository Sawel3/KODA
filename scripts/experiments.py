"""Measurement automation: encoder and decoder run as separate processes over a
full parameter grid, results written to CSV.

Usage:
  uv run scripts/experiments.py              # full plan from stage 2
  uv run scripts/experiments.py --quick      # smaller grid (sanity check)
  uv run scripts/experiments.py --files data/images/lena.pgm --m 1-32 --k 0-5

Results:
  docs/results/results.csv  one row per (file, mode, predictor, code, parameter)
  docs/results/summary.csv  best and auto parameter for every file and code
"""

import argparse
import concurrent.futures as cf
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from koda.analysis import FileStats, default_mode, describe_file
from koda.codes import Code
from koda.parameters import expected_length
from koda.preprocessing import Mode, Predictor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "docs" / "results"

COLUMNS = [
    "file", "group", "mode", "predictor", "code", "param", "auto", "N",
    "input_bytes", "output_bytes", "stream_bits", "L_no_header", "L_with_header",
    "H_raw", "H_coded", "redundancy", "efficiency_pct", "compression_ratio",
    "L_geom_model", "t_encode_s", "t_decode_s", "lossless",
]  # fmt: skip


@dataclass
class Task:
    path: Path
    group: str
    mode: Mode
    predictor: Predictor
    code: Code
    param: int | str  # int or "auto"
    stats: FileStats


def parse_range(text: str) -> list[int]:
    """'1-16,20,32' -> [1..16, 20, 32]"""
    result: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            result.extend(range(int(lo), int(hi) + 1))
        else:
            result.append(int(part))
    return sorted(set(result))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_output(line: str) -> dict[str, str]:
    return dict(p.split("=", 1) for p in line.split())


def run_task(task: Task, tmp_dir: Path, repeats: int, use_numba: bool = False) -> dict[str, Any]:
    mode, pred = task.mode.name.lower(), task.predictor.name.lower()
    code = task.code.name.lower()
    base = f"{task.path.stem}_{mode}_{pred}_{code}_{task.param}"
    compressed = tmp_dir / f"{base}.kgl"
    restored = tmp_dir / f"{base}.pgm"
    py = sys.executable
    t_enc, t_dec = [], []
    enc_out: dict[str, str] = {}
    for _ in range(repeats):
        e = subprocess.run(
            [py, "-m", "koda.encoder", task.path, compressed, "--code", code,
             "--param", str(task.param), "--mode", mode, "--predictor", pred],
            capture_output=True, text=True,
        )  # fmt: skip
        if e.returncode != 0:
            raise RuntimeError(f"encoder: {e.stderr.strip()} ({base})")
        d = subprocess.run(
            [py, "-m", "koda.decoder", compressed, restored, *(["--numba"] if use_numba else [])],
            capture_output=True,
            text=True,
        )
        if d.returncode != 0:
            raise RuntimeError(f"decoder: {d.stderr.strip()} ({base})")
        enc_out, dec_out = parse_output(e.stdout), parse_output(d.stdout)
        t_enc.append(float(enc_out["time"]))
        t_dec.append(float(dec_out["time"]))
    lossless = sha256(task.path) == sha256(restored)
    output_bytes = compressed.stat().st_size
    input_bytes = task.path.stat().st_size
    compressed.unlink()
    restored.unlink()

    s = task.stats
    param = int(enc_out["param"])
    bits = int(enc_out["bits"])
    l_no_header = bits / s.n
    return {
        "file": s.file,
        "group": task.group,
        "mode": mode,
        "predictor": pred if task.mode == Mode.DIFF else "-",
        "code": code,
        "param": param,
        "auto": int(task.param == "auto"),
        "N": s.n,
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "stream_bits": bits,
        "L_no_header": round(l_no_header, 5),
        "L_with_header": round(8 * output_bytes / s.n, 5),
        "H_raw": round(s.entropy_raw, 5),
        "H_coded": round(s.entropy_coded, 5),
        "redundancy": round(l_no_header - s.entropy_coded, 5),
        "efficiency_pct": round(100 * s.entropy_coded / l_no_header, 3),
        "compression_ratio": round(input_bytes / output_bytes, 5),
        "L_geom_model": round(expected_length(task.code, param, s.mean_coded), 5),
        "t_encode_s": round(sum(t_enc) / len(t_enc), 4),
        "t_decode_s": round(sum(t_dec) / len(t_dec), 4),
        "lossless": int(lossless),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best parameter (exhaustive search) and auto parameter for every
    file/mode/predictor/code combination; the Rice code is Golomb with m = 2^k."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["file"], r["group"], r["mode"], r["predictor"]), []).append(r)
    result = []
    for (file, group, mode, predictor), rr in groups.items():
        for name in ("golomb", "rice", "expgolomb"):
            if name == "rice":
                grid = [
                    r
                    for r in rr
                    if r["code"] == "golomb"
                    and not r["auto"]
                    and r["param"] & (r["param"] - 1) == 0
                ]
            else:
                grid = [r for r in rr if r["code"] == name and not r["auto"]]
            if not grid:
                continue
            auto = next((r for r in rr if r["code"] == name and r["auto"]), None)
            # best from the grid; the auto parameter counts too (the grid may lack it)
            best = min(grid + ([auto] if auto else []), key=lambda r: r["stream_bits"])
            best_param = best["param"]
            if name == "rice":
                best_param = best_param.bit_length() - 1  # report k
            result.append({
                "file": file, "group": group, "mode": mode, "predictor": predictor,
                "code": name, "H_raw": best["H_raw"], "H_coded": best["H_coded"],
                "best_param": best_param, "L_best": best["L_no_header"],
                "auto_param": auto["param"] if auto else "",
                "L_auto": auto["L_no_header"] if auto else "",
                "redundancy": best["redundancy"],
                "efficiency_pct": best["efficiency_pct"],
                "compression_ratio": best["compression_ratio"],
                "all_lossless": int(all(r["lossless"] for r in grid)),
            })  # fmt: skip
    return result


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measurements over a parameter grid")
    ap.add_argument("--files", nargs="*", type=Path, default=None,
                    help="PGM files (default: everything in data/)")  # fmt: skip
    ap.add_argument("--m", default="1-128,256", help="m values, e.g. '1-128,256'")
    ap.add_argument("--k", default="0-8", help="k values, e.g. '0-8'")
    ap.add_argument("--quick", action="store_true",
                    help="small grid: m = 1-16,20,24,32,48,64,96,128, k = 0-8")  # fmt: skip
    ap.add_argument("--comparative", action="store_true",
                    help="also raw mode for normal/laplace files and images")  # fmt: skip
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="number of parallel measurements")  # fmt: skip
    ap.add_argument("--repeats", type=int, default=1, help="runs to average the time over")
    ap.add_argument("--numba", action="store_true", help="decoder with numba")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args(argv)

    files = args.files or sorted(DATA.glob("*/*.pgm"))
    if not files:
        print("No test files found (pass --files).", file=sys.stderr)
        return 1
    if args.quick:
        args.m, args.k = "1-16,20,24,32,48,64,96,128", "0-8"
    m_values, k_values = parse_range(args.m), parse_range(args.k)

    # (file, group, mode, predictor) configurations following the stage 2 plan.
    configs: list[tuple[Path, str, Mode, Predictor]] = []
    for path in files:
        mode = default_mode(path)
        group = "image" if mode == Mode.DIFF else "distribution"
        if mode == Mode.DIFF:
            configs += [(path, group, mode, Predictor.LEFT), (path, group, mode, Predictor.MED)]
        else:
            configs.append((path, group, mode, Predictor.LEFT))
        if args.comparative and mode in (Mode.DIFF, Mode.CENTER):
            configs.append((path, group, Mode.RAW, Predictor.LEFT))

    tasks = []
    for path, group, mode, predictor in configs:
        stats = describe_file(path, mode, predictor)
        for code, values in ((Code.GOLOMB, m_values), (Code.EXPGOLOMB, k_values)):
            for param in [*values, "auto"]:
                tasks.append(Task(path, group, mode, predictor, code, param, stats))

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(configs)} configurations, {len(tasks)} measurements, {args.workers} in parallel")
    rows: list[dict[str, Any]] = []
    errors = 0
    t0 = time.time()
    with (
        tempfile.TemporaryDirectory() as tmp,
        cf.ThreadPoolExecutor(max_workers=args.workers) as ex,
    ):
        futures = [ex.submit(run_task, t, Path(tmp), args.repeats, args.numba) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            try:
                r = fut.result()
                rows.append(r)
                if not r["lossless"]:
                    errors += 1
                    print(f"  LOSSLESS ERROR: {r['file']} {r['code']} {r['param']}")
            except RuntimeError as e:
                errors += 1
                print(f"  {e}")
            if i % 50 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)}  ({time.time() - t0:.0f} s)")

    rows.sort(
        key=lambda r: (r["group"], r["file"], r["mode"], r["predictor"], r["code"],
                       r["auto"], r["param"])
    )  # fmt: skip
    write_csv(args.out / "results.csv", rows, COLUMNS)
    summary = summarize(rows)
    if summary:
        write_csv(args.out / "summary.csv", summary, list(summary[0].keys()))
    print(f"Saved {len(rows)} rows to {args.out}. Errors: {errors}.")
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
