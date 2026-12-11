"""Data preparation: raw / center / diff modes, left / MED predictors and the
mapping of signed integers to non-negative ones."""

from enum import IntEnum

import numpy as np

from koda._jit import jit_functions

INITIAL_VALUE = 128  # prediction of the first image pixel


class Mode(IntEnum):
    RAW = 0
    CENTER = 1
    DIFF = 2


class Predictor(IntEnum):
    LEFT = 0
    MED = 1


def to_unsigned(e: np.ndarray) -> np.ndarray:
    """M(e) = 2e for e >= 0, -2e - 1 for e < 0."""
    e = e.astype(np.int64)
    return np.where(e >= 0, 2 * e, -2 * e - 1)


def to_signed(n: np.ndarray) -> np.ndarray:
    """Inverse of to_unsigned."""
    n = n.astype(np.int64)
    return np.where(n % 2 == 0, n // 2, -(n + 1) // 2)


def predict(x: np.ndarray, predictor: Predictor) -> np.ndarray:
    """Prediction for image x (int64, shape h x w).

    left: left neighbour; in the first column the pixel above; first pixel 128.
    med:  JPEG-LS median predictor (a = left, b = above, c = above-left);
          at the borders a missing neighbour is replaced as in the left mode.
    """
    a = np.empty_like(x)  # left (with the border rule)
    a[:, 1:] = x[:, :-1]
    a[1:, 0] = x[:-1, 0]
    a[0, 0] = INITIAL_VALUE
    if predictor == Predictor.LEFT:
        return a
    if predictor != Predictor.MED:
        raise ValueError("unknown predictor")
    b = np.empty_like(x)  # above
    b[1:, :] = x[:-1, :]
    b[0, :] = a[0, :]
    c = np.empty_like(x)  # above-left
    c[1:, 1:] = x[:-1, :-1]
    c[1:, 0] = b[1:, 0]
    c[0, :] = a[0, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return np.where(c >= hi, lo, np.where(c <= lo, hi, a + b - c))


def prepare(
    pixels: np.ndarray,
    mode: Mode,
    predictor: Predictor = Predictor.LEFT,
    offset: int | None = None,
) -> tuple[np.ndarray, int]:
    """Turns pixels into a sequence of non-negative integers to encode.

    Returns (int64 sequence, offset). Default offset:
    raw -> minimum value in the file, center -> rounded mean.
    """
    x = pixels.astype(np.int64)
    if mode == Mode.RAW:
        if offset is None:
            offset = int(x.min()) if x.size else 0
        v = x - offset
        if v.size and v.min() < 0:
            raise ValueError(f"offset {offset} is larger than the minimum value in the file")
        return v.ravel(), offset
    if mode == Mode.CENTER:
        if offset is None:
            offset = int(np.floor(x.mean() + 0.5)) if x.size else 0
        return to_unsigned(x - offset).ravel(), offset
    if mode == Mode.DIFF:
        return to_unsigned(x - predict(x, predictor)).ravel(), 0
    raise ValueError("unknown mode")


def restore(
    sequence: np.ndarray,
    mode: Mode,
    predictor: Predictor,
    offset: int,
    height: int,
    width: int,
    use_numba: bool = False,
) -> np.ndarray:
    """Inverse of prepare(): restores uint8 pixels from the non-negative sequence."""
    v = np.asarray(sequence, dtype=np.int64)
    if mode == Mode.RAW:
        x = v + offset
    elif mode == Mode.CENTER:
        x = to_signed(v) + offset
    elif mode == Mode.DIFF:
        x = _restore_diff(to_signed(v).reshape(height, width), predictor, use_numba).ravel()
    else:
        raise ValueError("unknown mode")
    if x.size and (x.min() < 0 or x.max() > 255):
        raise ValueError("restored values outside 0-255 (corrupted file?)")
    return x.astype(np.uint8).reshape(height, width)


def _restore_diff(e: np.ndarray, predictor: Predictor, use_numba: bool = False) -> np.ndarray:
    if predictor == Predictor.LEFT:
        # First column: cumulative sum downwards from 128, then a cumulative
        # sum to the right in every row.
        x = e.copy()
        x[0, 0] += INITIAL_VALUE
        x[:, 0] = np.cumsum(x[:, 0])
        return np.cumsum(x, axis=1)
    if predictor == Predictor.MED:
        return _restore_med(e, use_numba)
    raise ValueError("unknown predictor")


def _restore_med(e: np.ndarray, use_numba: bool = False) -> np.ndarray:
    """Restoring for MED: the dependency on neighbours forces a sequential pass;
    rows are processed in order, with a loop over the columns in each row."""
    h, w = e.shape
    x = np.zeros((h, w), dtype=np.int64)
    if use_numba:
        jit_functions()["med"](e.astype(np.int64), x)
    else:
        _restore_med_lists(e.astype(np.int64).tolist(), x)
    return x


def _restore_med_lists(e: list[list[int]], x: np.ndarray) -> None:
    h, w = len(e), len(e[0])
    prev: list[int] = []
    result = []
    for i in range(h):
        ei = e[i]
        row = [0] * w
        for j in range(w):
            if j > 0:
                a = row[j - 1]
            elif i > 0:
                a = prev[0]
            else:
                a = INITIAL_VALUE
            if i == 0:
                p = a
            else:
                b = prev[j]
                c = prev[j - 1] if j > 0 else b
                if c >= max(a, b):
                    p = min(a, b)
                elif c <= min(a, b):
                    p = max(a, b)
                else:
                    p = a + b - c
            row[j] = p + ei[j]
        result.append(row)
        prev = row
    x[:, :] = np.array(result, dtype=np.int64)


def restore_med_loop(e, x):
    """The same loop on NumPy arrays (compiled by numba when available)."""
    h, w = e.shape
    for i in range(h):
        for j in range(w):
            if j > 0:
                a = x[i, j - 1]
            elif i > 0:
                a = x[i - 1, 0]
            else:
                a = INITIAL_VALUE
            if i == 0:
                p = a
            else:
                b = x[i - 1, j]
                c = x[i - 1, j - 1] if j > 0 else b
                hi = a if a > b else b
                lo = a if a < b else b
                if c >= hi:
                    p = lo
                elif c <= lo:
                    p = hi
                else:
                    p = a + b - c
            x[i, j] = p + e[i, j]
