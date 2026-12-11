"""Input data statistics: histograms, entropy (computed independently of the
coder, from the data histogram) and auto parameters."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from koda.parameters import auto_k, auto_m
from koda.pgm import read_pgm
from koda.preprocessing import Mode, Predictor, prepare


def histogram(sequence: np.ndarray) -> np.ndarray:
    """Occurrence counts of values 0..max."""
    return np.bincount(np.asarray(sequence, dtype=np.int64).ravel())


def entropy(sequence: np.ndarray) -> float:
    """Zero-order entropy H = -sum p_i log2 p_i, p_i = n_i / N [bit/symbol]."""
    sequence = np.asarray(sequence, dtype=np.int64).ravel()
    if sequence.size == 0:
        return 0.0
    counts = histogram(sequence - int(sequence.min()))
    p = counts[counts > 0] / sequence.size
    return float(-(p * np.log2(p)).sum())


def default_mode(path: str | Path) -> Mode:
    """Mode from the measurement plan: geometr/uniform -> raw,
    laplace/normal -> center, everything else (images) -> diff."""
    name = Path(path).name.lower()
    if name.startswith(("geometr", "uniform")):
        return Mode.RAW
    if name.startswith(("laplace", "normal")):
        return Mode.CENTER
    return Mode.DIFF


def config_name(mode: Mode, predictor: Predictor) -> str:
    """'raw', 'center', 'diff_left' or 'diff_med'."""
    name = mode.name.lower()
    return f"{name}_{predictor.name.lower()}" if mode == Mode.DIFF else name


@dataclass
class FileStats:
    file: str
    mode: Mode
    predictor: Predictor
    offset: int
    n: int
    entropy_raw: float
    entropy_coded: float
    mean_coded: float
    max_coded: int
    m_auto: int
    k_auto: int
    raw: np.ndarray
    coded: np.ndarray


def describe_file(path: str | Path, mode: Mode, predictor: Predictor = Predictor.LEFT) -> FileStats:
    """Statistics of the raw data and of the coded sequence."""
    image = read_pgm(path)
    raw = image.pixels.ravel()
    coded, offset = prepare(image.pixels, mode, predictor)
    mean = float(coded.mean())
    return FileStats(
        file=Path(path).name,
        mode=mode,
        predictor=predictor if mode == Mode.DIFF else Predictor.LEFT,
        offset=offset,
        n=int(coded.size),
        entropy_raw=entropy(raw),
        entropy_coded=entropy(coded),
        mean_coded=mean,
        max_coded=int(coded.max()),
        m_auto=auto_m(mean),
        k_auto=auto_k(mean),
        raw=raw,
        coded=coded,
    )


def plot_histograms(stats: FileStats, out_dir: Path) -> Path:
    """Histograms of the raw data and of the coded sequence (needs matplotlib)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.4))
    h1 = histogram(stats.raw)
    ax1.bar(np.arange(h1.size), h1, width=1.0, color="#4C72B0")
    ax1.set_title(f"{stats.file}: raw data, H = {stats.entropy_raw:.3f} bit")
    ax1.set_xlabel("pixel value")
    ax1.set_ylabel("count")
    h2 = histogram(stats.coded)
    ax2.bar(np.arange(h2.size), h2, width=1.0, color="#DD8452")
    config = config_name(stats.mode, stats.predictor)
    ax2.set_title(f"coded sequence ({config}), H = {stats.entropy_coded:.3f} bit")
    ax2.set_xlabel("coded value n")
    upper = int(np.searchsorted(np.cumsum(h2), 0.999 * h2.sum())) + 1
    ax2.set_xlim(-0.5, max(upper, 10) + 0.5)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"hist_{Path(stats.file).stem}_{config}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
