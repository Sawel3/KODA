"""Lossless Golomb and exponential Golomb coding of 8-bit PGM images (KODA project no. 4).

Codeword convention follows the KODA lecture:
  * Golomb: quotient q in unary as q ones terminated by a zero, remainder in
    truncated binary,
  * Exp-Golomb: z zeros, then x = n + 2^k in binary (starting with a 1).
Bits are written MSB first; the last byte is padded with zeros.
"""
