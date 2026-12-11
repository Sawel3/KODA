# KODA project no. 4: Golomb and exponential Golomb codes

Lossless encoder and decoder for 8-bit PGM files, plus measurement scripts
following the stage 2 assumptions.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 is pinned in `.python-version`.

```
uv sync                         # encoder/decoder + dev tools (pytest, ruff, ty)
uv sync --all-extras            # + numba (fast decoder) and matplotlib/pandas (plots)
```

numba is pinned to 0.62, the last release with macOS x86_64 wheels.

Test data lives in `data/`:

```
data/
  images/          barbara.pgm, boat.pgm, chronometer.pgm, lena.pgm, mandril.pgm, peppers.pgm
  distributions/   geometr_05.pgm, laplace_10.pgm, normal_30.pgm, uniform.pgm, ...
```

## Encoder and decoder

```
uv run koda-encode <input.pgm> <output> --code golomb|expgolomb --param <m or k>|auto
                   --mode raw|center|diff [--predictor left|med] [--offset <c>]
uv run koda-decode <input> <output.pgm> [--numba]
```

Examples:

```
uv run koda-encode data/images/lena.pgm lena.kgl --code golomb --param auto --mode diff --predictor med
uv run koda-decode lena.kgl lena_out.pgm

uv run koda-encode data/distributions/laplace_10.pgm l10.kgl --code expgolomb --param 3 --mode center
uv run koda-decode l10.kgl l10_out.pgm
```

The encoder prints a single result line, e.g.
`symbols=262144 bits=1212595 param=6 code=golomb mode=diff predictor=med offset=0 output_bytes=151634 time=0.0313`.

Data preparation modes:

| Mode | Encoded sequence | For data |
| --- | --- | --- |
| `raw` | value − c (by default c = minimum value in the file) | geometric, uniform |
| `center` | M(value − c), c = rounded mean | normal, Laplace |
| `diff` | M(prediction error), predictor `left` or `med` | images |

M(e) = 2e for e ≥ 0 and −2e − 1 for e < 0.

The `left` predictor is the left neighbour. In the first column the pixel above
is used, and 128 for the first pixel. The `med` predictor is the JPEG-LS median
predictor (neighbours: left, above, above-left).

`--param auto`:

- Golomb: m = ⌈log(1 + ρ) / log(1/ρ)⌉, where ρ = μ / (1 + μ) and μ is the mean of the encoded sequence.
- Exp-Golomb: the k minimising the expected codeword length for a geometric distribution with the same mean.

### Compressed file format

| Field | Bytes | Contents |
| --- | --- | --- |
| magic | 4 | `KGL1` |
| code | 1 | 0 = Golomb, 1 = Exp-Golomb |
| parameter | 4 | m or k |
| mode and predictor | 1 | low 4 bits: mode (0 raw, 1 center, 2 diff); high: predictor (0 left, 1 med) |
| offset | 1 | c |
| symbol count | 8 | |
| PGM header length | 2 | |
| PGM header | variable | copy of the original header |
| bit stream | variable | codewords MSB first, last byte padded with zeros |

The fixed header part is 21 bytes, all numbers are big-endian. The decoder needs
no additional file.

Codewords follow the lecture convention:

- Golomb: quotient as q ones terminated by a zero, remainder in truncated binary.
- Exp-Golomb: z zeros, then x = n + 2^k in binary.

## Layout

| Path | Contents |
| --- | --- |
| `src/koda/pgm.py` | PGM reading |
| `src/koda/preprocessing.py` | modes, predictors, signed mapping, restoring |
| `src/koda/codes.py` | codeword lengths, encoding, decoding (+ numba loops) |
| `src/koda/parameters.py` | auto selection of m and k, expected length |
| `src/koda/container.py` | compressed file header |
| `src/koda/analysis.py` | entropy, histograms, file statistics |
| `src/koda/encoder.py`, `decoder.py` | two separate CLI apps, exchanging data only through the file |
| `scripts/analyze.py` | entropy and auto parameters of the test files |
| `scripts/experiments.py` | full parameter grid: encoder and decoder as separate processes, SHA-256 check |
| `scripts/numba_benchmark.py` | encoding/decoding times without and with numba |
| `scripts/plots.py` | L(m), L(k) plots, redundancy summaries, histograms |
| `tests/` | pytest tests |
| `docs/results/` | CSV results |
| `docs/figures/` | figures |

## Measurements

```
uv run scripts/analyze.py                 # entropies and auto parameters
uv run scripts/experiments.py --quick     # small grid
uv run scripts/experiments.py             # full stage 2 plan: m = 1..128 and 256, k = 0..8
uv run scripts/numba_benchmark.py
uv run scripts/plots.py --histograms
```

`experiments.py` writes:

- `docs/results/results.csv`: one row per file, mode, predictor, code and parameter.
  Columns: L without and with header, H of raw and coded data, redundancy,
  efficiency, compression ratio, expected length from the geometric model, times,
  losslessness.
- `docs/results/summary.csv`: best parameter (exhaustive search) and auto
  parameter for Golomb, Rice (m = 2^k) and Exp-Golomb.

Losslessness is a reported metric: for every measurement the restored file is
compared with the original by SHA-256 (`lossless` column in `results.csv`,
`all_lossless` in `summary.csv`, and the `lossless_check.png` figure).

`plots.py` writes to `docs/figures`:

| Figure | Shows |
| --- | --- |
| `L_<file>_<config>.png` | mean length versus m and k, entropy, auto parameter |
| `redundancy_<group>.png` | L − H of the best parameter, Golomb / Rice / Exp-Golomb |
| `compression_ratio.png` | input / output size (below 1 = expansion) |
| `auto_vs_best.png` | extra bits of the mean-based rule versus exhaustive search |
| `prediction_gain.png` | image entropy before and after left / MED prediction |
| `model_vs_measured.png` | measured length versus the geometric model |
| `lossless_check.png` | SHA-256 verification for every file, code and parameter |
| `numba_times.png` | decoding time without and with numba |
| `hist_*.png` | histograms of raw and coded data |

Options: `--comparative` (also raw mode for normal/laplace and images),
`--repeats N`, `--workers N`, `--m 1-32,64`, `--k 0-5`, `--numba`.

## Development

```
uv run pytest -q
uv run ruff format && uv run ruff check
uv run ty check
```

Tests cover:

- codewords from the lecture tables (Golomb m = 1..7, Rice k = 1..3, Exp-Golomb k = 0),
- codeword lengths matching the formulas,
- encoder and decoder as separate processes on synthetic images in all modes,
- edge cases: m = 1 with value 510, m not a power of two, empty sequence, single
  symbol, truncated stream, invalid file,
- all 16 test files with the auto parameter.

numba tests are skipped if numba is not installed.
