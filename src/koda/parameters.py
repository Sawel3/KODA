"""Parameter selection (auto mode) based on a geometric source model."""

import math

import numpy as np

from koda.codes import MAX_K, MAX_M, Code, code_lengths


def auto_m(mean: float) -> int:
    """Optimal m for a geometric distribution with the given mean
    (Gallager, Van Voorhis): rho = mu / (1 + mu), m = ceil(log(1+rho) / log(1/rho))."""
    if mean <= 0:
        return 1
    rho = mean / (1.0 + mean)
    m = math.ceil(math.log(1.0 + rho) / math.log(1.0 / rho) - 1e-12)
    return int(min(max(m, 1), MAX_M))


def expected_length(code: Code, param: int, mean: float, max_n: int | None = None) -> float:
    """Mean codeword length for a geometric distribution with the given mean."""
    if mean <= 0:
        return float(code_lengths(np.array([0]), code, param)[0])
    rho = mean / (1.0 + mean)
    if max_n is None:  # tail below 1e-12
        max_n = math.ceil(math.log(1e-12) / math.log(rho)) + 1
    n = np.arange(max_n, dtype=np.int64)
    p = (1.0 - rho) * rho ** n.astype(np.float64)
    return float((p * code_lengths(n, code, param)).sum() / p.sum())


def auto_k(mean: float) -> int:
    """Exp-Golomb order k minimising the expected codeword length under a
    geometric model with the same mean (there is no closed-form formula)."""
    return min(range(MAX_K + 1), key=lambda k: expected_length(Code.EXPGOLOMB, k, mean))


def auto_param(code: Code, sequence: np.ndarray) -> int:
    mean = float(np.mean(sequence)) if len(sequence) else 0.0
    return auto_m(mean) if code == Code.GOLOMB else auto_k(mean)
