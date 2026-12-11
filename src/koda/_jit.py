"""Lazy numba compilation of the decoder loops.

Importing numba alone takes longer than decoding one image without it, so the
loops are compiled only on request.
"""

import importlib.util
from collections.abc import Callable
from typing import Any

_JIT: dict[str, Callable[..., Any]] | None = None


def numba_available() -> bool:
    return importlib.util.find_spec("numba") is not None


def jit_functions() -> dict[str, Callable[..., Any]]:
    global _JIT
    if _JIT is None:
        try:
            from numba import njit
        except ImportError as e:
            raise RuntimeError("numba is not installed (uv sync --extra numba)") from e
        from koda import codes, preprocessing

        _JIT = {
            "golomb": njit(cache=True)(codes.decode_golomb_loop),
            "expgolomb": njit(cache=True)(codes.decode_expgolomb_loop),
            "med": njit(cache=True)(preprocessing.restore_med_loop),
        }
    return _JIT
