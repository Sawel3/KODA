"""End-to-end tests: encoder and decoder run as separate processes; the restored
file must be byte-for-byte identical to the input."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from koda._jit import numba_available
from koda.analysis import default_mode

ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = sorted((ROOT / "data").glob("*/*.pgm"))


def run(module: str, *args: str | Path) -> str:
    r = subprocess.run(
        [sys.executable, "-m", f"koda.{module}", *map(str, args)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def write_pgm(path: Path, pixels: np.ndarray, comment: bool = False) -> None:
    h, w = pixels.shape
    header = b"P5\n" + (b"# test\n" if comment else b"") + f"{w} {h}\n255\n".encode()
    path.write_bytes(header + pixels.astype(np.uint8).tobytes())


def synthetic_images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:37, 0:53]
    smooth = 100 + 60 * np.sin(xx / 7) * np.cos(yy / 5) + rng.normal(0, 3, xx.shape)
    return {
        "smooth": np.clip(smooth, 0, 255).astype(np.uint8),
        "random": rng.integers(0, 256, (20, 31)).astype(np.uint8),
        "extremes": np.tile(np.array([[0, 255], [255, 0]], np.uint8), (8, 9)),
        "constant": np.full((5, 6), 200, np.uint8),
        "row": rng.integers(0, 256, (1, 40)).astype(np.uint8),
        "column": rng.integers(0, 256, (40, 1)).astype(np.uint8),
    }


@pytest.mark.parametrize("name", list(synthetic_images()))
@pytest.mark.parametrize(
    "code,param",
    [
        ("golomb", "1"),
        ("golomb", "5"),
        ("golomb", "16"),
        ("golomb", "auto"),
        ("expgolomb", "0"),
        ("expgolomb", "3"),
        ("expgolomb", "auto"),
    ],
)
@pytest.mark.parametrize(
    "mode,predictor", [("raw", "left"), ("center", "left"), ("diff", "left"), ("diff", "med")]
)
def test_lossless_synthetic(tmp_path, name, code, param, mode, predictor):
    src = tmp_path / "in.pgm"
    write_pgm(src, synthetic_images()[name], comment=(name == "smooth"))
    run("encoder", src, tmp_path / "x.kgl", "--code", code, "--param", param,
        "--mode", mode, "--predictor", predictor)  # fmt: skip
    run("decoder", tmp_path / "x.kgl", tmp_path / "out.pgm")
    assert (tmp_path / "out.pgm").read_bytes() == src.read_bytes()


def test_file_without_pgm_header(tmp_path):
    src = tmp_path / "data.bin"
    src.write_bytes(bytes(range(256)) * 3)
    run("encoder", src, tmp_path / "x.kgl", "--code", "golomb", "--param", "auto",
        "--mode", "diff")  # fmt: skip
    run("decoder", tmp_path / "x.kgl", tmp_path / "out.bin")
    assert (tmp_path / "out.bin").read_bytes() == src.read_bytes()


def test_output_file_size(tmp_path):
    src = tmp_path / "in.pgm"
    write_pgm(src, synthetic_images()["smooth"])
    out = run("encoder", src, tmp_path / "x.kgl", "--code", "golomb", "--param", "7",
              "--mode", "diff")  # fmt: skip
    result = dict(p.split("=") for p in out.split())
    pgm_header_len = len(b"P5\n53 37\n255\n")
    expected = 21 + pgm_header_len + (int(result["bits"]) + 7) // 8
    assert (tmp_path / "x.kgl").stat().st_size == expected


def test_invalid_compressed_file(tmp_path):
    (tmp_path / "bad.kgl").write_bytes(b"this is not an encoder file")
    r = subprocess.run(
        [sys.executable, "-m", "koda.decoder", tmp_path / "bad.kgl", tmp_path / "out.pgm"],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0 and "error" in r.stderr


NUMBA = pytest.mark.skipif(not numba_available(), reason="numba is not installed")


@pytest.mark.skipif(not TEST_FILES, reason="no test data in data/")
@pytest.mark.parametrize("path", TEST_FILES, ids=lambda p: p.name)
@pytest.mark.parametrize("decoder_args", [[], pytest.param(["--numba"], marks=NUMBA)],
                         ids=["python", "numba"])  # fmt: skip
def test_test_files_auto(tmp_path, path, decoder_args):
    mode = default_mode(path).name.lower()
    for code in ("golomb", "expgolomb"):
        for predictor in ("left", "med") if mode == "diff" else ("left",):
            run("encoder", path, tmp_path / "x.kgl", "--code", code, "--param", "auto",
                "--mode", mode, "--predictor", predictor)  # fmt: skip
            run("decoder", tmp_path / "x.kgl", tmp_path / "out.pgm", *decoder_args)
            assert (tmp_path / "out.pgm").read_bytes() == path.read_bytes()


@NUMBA
@pytest.mark.parametrize("name", list(synthetic_images()))
@pytest.mark.parametrize("code,param", [("golomb", "1"), ("golomb", "5"), ("expgolomb", "3")])
@pytest.mark.parametrize(
    "mode,predictor", [("raw", "left"), ("center", "left"), ("diff", "left"), ("diff", "med")]
)
def test_lossless_synthetic_numba(tmp_path, name, code, param, mode, predictor):
    src = tmp_path / "in.pgm"
    write_pgm(src, synthetic_images()[name])
    run("encoder", src, tmp_path / "x.kgl", "--code", code, "--param", param,
        "--mode", mode, "--predictor", predictor)  # fmt: skip
    run("decoder", tmp_path / "x.kgl", tmp_path / "out.pgm", "--numba")
    assert (tmp_path / "out.pgm").read_bytes() == src.read_bytes()
