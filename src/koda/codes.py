"""Golomb code of order m and exponential Golomb code of order k:
codeword lengths, vectorised NumPy encoding and decoding."""

from enum import IntEnum

import numpy as np

from koda._jit import jit_functions

MAX_M = 1 << 24  # parameter limits (more than enough)
MAX_K = 24


class Code(IntEnum):
    GOLOMB = 0
    EXPGOLOMB = 1


# ---------------------------------------------------------------------------
# Codeword lengths
# ---------------------------------------------------------------------------


def golomb_params(m: int) -> tuple[int, int]:
    """b = ceil(log2 m), c = 2^b - m (number of remainders coded on b-1 bits)."""
    b = (m - 1).bit_length()  # = ceil(log2 m) for m >= 1
    return b, (1 << b) - m


def golomb_lengths(n: np.ndarray, m: int) -> np.ndarray:
    n = np.asarray(n, dtype=np.int64)
    if m == 1:
        return n + 1
    b, c = golomb_params(m)
    q, r = np.divmod(n, m)
    return q + 1 + np.where(r < c, b - 1, b)


def expgolomb_lengths(n: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(n, dtype=np.int64) + (1 << k)
    lg = floor_log2(x)
    return 2 * lg - k + 1


def floor_log2(x: np.ndarray) -> np.ndarray:
    """floor(log2 x) for x >= 1, free of floating-point rounding errors."""
    x = np.asarray(x, dtype=np.int64)
    lg = np.zeros(x.shape, dtype=np.int64)
    y = x.copy()
    for s in (32, 16, 8, 4, 2, 1):
        big = y >= (1 << s)
        lg += np.where(big, s, 0)
        y = np.where(big, y >> s, y)
    return lg


def code_lengths(n: np.ndarray, code: Code, param: int) -> np.ndarray:
    if code == Code.GOLOMB:
        return golomb_lengths(n, param)
    if code == Code.EXPGOLOMB:
        return expgolomb_lengths(n, param)
    raise ValueError("unknown code")


def check_param(code: Code, param: int) -> None:
    if code == Code.GOLOMB and not (1 <= param <= MAX_M):
        raise ValueError(f"m must be in range 1..{MAX_M}")
    if code == Code.EXPGOLOMB and not (0 <= param <= MAX_K):
        raise ValueError(f"k must be in range 0..{MAX_K}")
    if code not in tuple(Code):
        raise ValueError("unknown code")


# ---------------------------------------------------------------------------
# Encoding (vectorised, NumPy)
# ---------------------------------------------------------------------------


def encode(n: np.ndarray, code: Code, param: int) -> tuple[bytes, int]:
    """Encodes a sequence of non-negative integers. Returns (stream bytes, bit count).

    Each codeword is a run of `run` ones (Golomb) or zeros (Exp-Golomb),
    followed by `nb` bits of value `v` (MSB first). In the Golomb code the
    terminating zero of the unary part is the most significant bit of that value.
    """
    n = np.asarray(n, dtype=np.int64).ravel()
    check_param(code, param)
    if n.size and n.min() < 0:
        raise ValueError("only non-negative integers can be encoded")

    if code == Code.GOLOMB:
        m = param
        if m == 1:
            run, v, nb = n, np.zeros_like(n), np.ones_like(n)
        else:
            b, c = golomb_params(m)
            run, r = np.divmod(n, m)
            short = r < c
            v = np.where(short, r, r + c)
            nb = 1 + np.where(short, b - 1, b)
        ones = True
    else:
        k = param
        x = n + (1 << k)
        lg = floor_log2(x)
        run, v, nb = lg - k, x, lg + 1
        ones = False

    lengths = run + nb
    total = int(lengths.sum())
    start = np.zeros(n.size, dtype=np.int64)
    if n.size:
        np.cumsum(lengths[:-1], out=start[1:])
    bits = np.zeros(total + 1, dtype=np.int8)

    if ones and n.size:
        # Runs of ones: +1 at the start, -1 past the end, cumulative sum.
        has_run = run > 0
        bits[start[has_run]] += 1
        bits[start[has_run] + run[has_run]] -= 1
        np.cumsum(bits, out=bits)

    v_start = start + run
    for j in range(int(nb.max()) if n.size else 0):
        mask = nb > j
        shift = nb[mask] - 1 - j
        bits[v_start[mask] + j] = (v[mask] >> shift) & 1

    return np.packbits(bits[:total].astype(np.uint8)).tobytes(), total


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def decode(
    stream: bytes, count: int, code: Code, param: int, use_numba: bool = False
) -> np.ndarray:
    """Decodes `count` symbols from the bit stream."""
    check_param(code, param)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    bits = np.unpackbits(np.frombuffer(stream, dtype=np.uint8))
    if use_numba:
        jit = jit_functions()
        result = np.zeros(count, dtype=np.int64)
        if code == Code.GOLOMB:
            b, c = golomb_params(param)
            end = jit["golomb"](bits, count, param, b, c, result)
        else:
            end = jit["expgolomb"](bits, count, param, result)
        if end < 0:
            raise _truncated_error()
        return result
    text = (bits + 48).tobytes().decode("ascii")  # '0'/'1'
    if code == Code.GOLOMB:
        return _decode_golomb_text(text, count, param)
    return _decode_expgolomb_text(text, count, param)


def _truncated_error() -> ValueError:
    return ValueError("bit stream ended before all symbols were read")


def _decode_golomb_text(t: str, count: int, m: int) -> np.ndarray:
    b, c = golomb_params(m)
    result = [0] * count
    pos, size = 0, len(t)
    find = t.find
    for i in range(count):
        z = find("0", pos)  # end of the unary part
        if z < 0:
            raise _truncated_error()
        q = z - pos
        pos = z + 1
        if m == 1:
            r = 0
        else:
            if pos + b - 1 > size:
                raise _truncated_error()
            r = int(t[pos : pos + b - 1], 2) if b > 1 else 0
            pos += b - 1
            if r >= c:
                if pos >= size:
                    raise _truncated_error()
                r = 2 * r + (t[pos] == "1") - c
                pos += 1
        result[i] = q * m + r
    return np.array(result, dtype=np.int64)


def _decode_expgolomb_text(t: str, count: int, k: int) -> np.ndarray:
    result = [0] * count
    pos, size = 0, len(t)
    find = t.find
    shift = 1 << k
    for i in range(count):
        j = find("1", pos)  # the first one ends the zero prefix
        if j < 0:
            raise _truncated_error()
        length = (j - pos) + k + 1
        if j + length > size:
            raise _truncated_error()
        result[i] = int(t[j : j + length], 2) - shift
        pos = j + length
    return np.array(result, dtype=np.int64)


def decode_golomb_loop(bits, count, m, b, c, result):
    """Version for numba (on a bit array). Returns the end position or -1."""
    pos = 0
    size = bits.shape[0]
    for i in range(count):
        q = 0
        while pos < size and bits[pos] == 1:
            q += 1
            pos += 1
        if pos >= size:
            return -1
        pos += 1  # zero terminating the unary part
        r = 0
        if m > 1:
            if pos + b - 1 > size:
                return -1
            for _ in range(b - 1):
                r = 2 * r + int(bits[pos])
                pos += 1
            if r >= c:
                if pos >= size:
                    return -1
                r = 2 * r + int(bits[pos]) - c
                pos += 1
        result[i] = q * m + r
    return pos


def decode_expgolomb_loop(bits, count, k, result):
    pos = 0
    size = bits.shape[0]
    for i in range(count):
        z = 0
        while pos < size and bits[pos] == 0:
            z += 1
            pos += 1
        length = z + k + 1
        if pos + length > size:
            return -1
        x = 0
        for _ in range(length):
            x = 2 * x + int(bits[pos])
            pos += 1
        result[i] = x - (1 << k)
    return pos
