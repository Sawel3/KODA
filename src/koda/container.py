"""Compressed file header (KGL1 format)."""

import struct
from dataclasses import dataclass
from typing import Self

from koda.codes import Code
from koda.preprocessing import Mode, Predictor

MAGIC = b"KGL1"  # format identifier and version

# magic(4) code(1) parameter(4) mode+predictor(1) offset(1)
# symbol count(8) PGM header length(2)  -> 21 bytes in total
HEADER_FORMAT = ">4sBIBBQH"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
assert HEADER_SIZE == 21


@dataclass
class Header:
    code: Code
    param: int
    mode: Mode
    predictor: Predictor
    offset: int
    n_symbols: int
    pgm_header: bytes

    def to_bytes(self) -> bytes:
        if not 0 <= self.offset <= 255:
            raise ValueError("offset must fit in a single byte")
        if len(self.pgm_header) > 0xFFFF:
            raise ValueError("PGM header too long")
        fixed = struct.pack(
            HEADER_FORMAT,
            MAGIC,
            self.code,
            self.param,
            (self.predictor << 4) | self.mode,
            self.offset,
            self.n_symbols,
            len(self.pgm_header),
        )
        return fixed + self.pgm_header

    @classmethod
    def from_bytes(cls, data: bytes) -> tuple[Self, int]:
        """Returns (header, start position of the bit stream)."""
        if len(data) < HEADER_SIZE:
            raise ValueError("file too short")
        magic, code, param, mode_pred, offset, count, pgm_len = struct.unpack_from(
            HEADER_FORMAT, data
        )
        if magic != MAGIC:
            raise ValueError("not a file produced by the encoder (wrong magic)")
        end = HEADER_SIZE + pgm_len
        if len(data) < end:
            raise ValueError("file truncated inside the PGM header")
        try:
            header = cls(
                Code(code),
                param,
                Mode(mode_pred & 0x0F),
                Predictor(mode_pred >> 4),
                offset,
                count,
                data[HEADER_SIZE:end],
            )
        except ValueError as e:
            raise ValueError("invalid header fields") from e
        return header, end
