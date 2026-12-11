"""Reading 8-bit binary PGM (P5) files."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Image:
    pixels: np.ndarray  # uint8, shape (height, width)
    header: bytes  # original PGM header (empty for a raw file)


def read_pgm(path: str | Path) -> Image:
    """Reads an 8-bit PGM (P5). A file without a P5 header is treated as a byte
    sequence (a 1 x N image), so the coder also works for arbitrary data."""
    data = Path(path).read_bytes()
    if not data.startswith(b"P5"):
        return Image(np.frombuffer(data, dtype=np.uint8).reshape(1, -1).copy(), b"")

    fields: list[bytes] = []
    i = 2
    while len(fields) < 3:
        if i >= len(data):
            raise ValueError(f"{path}: incomplete PGM header")
        ch = data[i : i + 1]
        if ch.isspace():
            i += 1
        elif ch == b"#":  # comment until end of line
            while i < len(data) and data[i : i + 1] not in (b"\n", b"\r"):
                i += 1
        else:
            j = i
            while j < len(data) and not data[j : j + 1].isspace():
                j += 1
            fields.append(data[i:j])
            i = j
    i += 1  # single whitespace after maxval
    width, height, maxval = (int(f) for f in fields)
    if maxval > 255:
        raise ValueError(f"{path}: only 8-bit images are supported (maxval={maxval})")
    pixels = np.frombuffer(data, dtype=np.uint8, offset=i)
    if pixels.size != width * height:
        raise ValueError(f"{path}: expected {width * height} pixels, got {pixels.size}")
    return Image(pixels.reshape(height, width).copy(), data[:i])


def shape_from_header(header: bytes, n_symbols: int) -> tuple[int, int]:
    """(height, width) read from a copy of the PGM header (1 x N for a raw file)."""
    if not header:
        return 1, n_symbols
    fields: list[bytes] = []
    for line in header[2:].splitlines():
        line = line.split(b"#", 1)[0]
        fields.extend(line.split())
    width, height = int(fields[0]), int(fields[1])
    return height, width
