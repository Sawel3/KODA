"""Code tests: codewords from the lecture tables, lengths, losslessness, edge cases."""

import numpy as np
import pytest

from koda._jit import numba_available
from koda.codes import (
    Code,
    code_lengths,
    decode,
    decode_expgolomb_loop,
    decode_golomb_loop,
    encode,
    golomb_params,
)
from koda.container import Header
from koda.parameters import auto_m, expected_length
from koda.preprocessing import (
    Mode,
    Predictor,
    predict,
    restore_med_loop,
    to_signed,
    to_unsigned,
)


def codeword(n: int, code: Code, param: int) -> str:
    """Codeword of a single integer as a '0'/'1' string."""
    stream, bits = encode(np.array([n]), code, param)
    return "".join(str(b) for b in np.unpackbits(np.frombuffer(stream, np.uint8))[:bits])


# KODA lecture, "Prefix codes", slide 39: Golomb codewords of order m = 1..7
# for i = 0..10 (unary ones terminated by a zero; a bar separates the parts).
GOLOMB_TABLE = {
    1: "0 10 110 1110 11110 111110 1111110 11111110 111111110 1111111110 11111111110",
    2: "0|0 0|1 10|0 10|1 110|0 110|1 1110|0 1110|1 11110|0 11110|1 111110|0",
    3: "0|0 0|10 0|11 10|0 10|10 10|11 110|0 110|10 110|11 1110|0 1110|10",
    4: "0|00 0|01 0|10 0|11 10|00 10|01 10|10 10|11 110|00 110|01 110|10",
    5: "0|00 0|01 0|10 0|110 0|111 10|00 10|01 10|10 10|110 10|111 110|00",
    6: "0|00 0|01 0|100 0|101 0|110 0|111 10|00 10|01 10|100 10|101 10|110",
    7: "0|00 0|010 0|011 0|100 0|101 0|110 0|111 10|00 10|010 10|011 10|100",
}

# Slide 46: exponential Golomb codewords (k = 0) for 0..14.
EXPGOLOMB_0_TABLE = (
    "1 010 011 00100 00101 00110 00111 0001000 0001001 0001010 "
    "0001011 0001100 0001101 0001110 0001111"
)

# Slide 43: Rice code of order k for i = 1..10. The slide uses the opposite
# unary convention (zeros terminated by a one) and numbering from 1, so we
# compare after flipping the unary bits and shifting by 1.
RICE_TABLE = {
    1: "1|0 1|1 01|0 01|1 001|0 001|1 0001|0 0001|1 00001|0 00001|1",
    2: "1|00 1|01 1|10 1|11 01|00 01|01 01|10 01|11 001|00 001|01",
    3: "1|000 1|001 1|010 1|011 1|100 1|101 1|110 1|111 01|000 01|001",
}

FLIP = str.maketrans("01", "10")


@pytest.mark.parametrize("m", sorted(GOLOMB_TABLE))
def test_golomb_codewords_from_lecture(m):
    expected = [s.replace("|", "") for s in GOLOMB_TABLE[m].split()]
    assert [codeword(i, Code.GOLOMB, m) for i in range(11)] == expected


def test_expgolomb_codewords_from_lecture():
    expected = EXPGOLOMB_0_TABLE.split()
    assert [codeword(i, Code.EXPGOLOMB, 0) for i in range(15)] == expected


@pytest.mark.parametrize("k", sorted(RICE_TABLE))
def test_rice_codewords_from_lecture(k):
    for i, s in enumerate(RICE_TABLE[k].split(), start=1):
        unary, remainder = s.split("|")
        assert codeword(i - 1, Code.GOLOMB, 2**k) == unary.translate(FLIP) + remainder


def test_rice_examples_from_lecture():
    # Slide 42: R3(12) = 01 100, R3(19) = 001 011 (0..01 convention).
    assert codeword(12, Code.GOLOMB, 8) == "01".translate(FLIP) + "100"
    assert codeword(19, Code.GOLOMB, 8) == "001".translate(FLIP) + "011"


def test_expgolomb_order_k_intervals():
    # Exp-Golomb k: length 2*floor(log2(n + 2^k)) - k + 1.
    for k in range(6):
        for n in range(300):
            s = codeword(n, Code.EXPGOLOMB, k)
            x = n + 2**k
            assert len(s) == 2 * (x.bit_length() - 1) - k + 1
            assert int(s, 2) == x


@pytest.mark.parametrize(
    "code,params",
    [
        (Code.GOLOMB, [1, 2, 3, 5, 6, 7, 8, 13, 64, 100, 127, 128, 255, 256, 1000]),
        (Code.EXPGOLOMB, [0, 1, 2, 3, 5, 8, 12]),
    ],
)
def test_lengths_match_encoder(code, params):
    n = np.arange(0, 600)
    for p in params:
        lengths = code_lengths(n, code, p)
        _, bits = encode(n, code, p)
        assert int(lengths.sum()) == bits
        for i in (0, 1, 7, 100, 599):
            assert len(codeword(i, code, p)) == lengths[i]


@pytest.mark.parametrize("use_numba", [False, True])
@pytest.mark.parametrize(
    "code,params",
    [
        (Code.GOLOMB, [1, 2, 3, 4, 5, 7, 12, 64, 100, 129, 256]),
        (Code.EXPGOLOMB, [0, 1, 2, 4, 8, 15]),
    ],
)
def test_encode_decode(code, params, use_numba):
    if use_numba and not numba_available():
        pytest.skip("numba is not installed")
    rng = np.random.default_rng(1)
    for p in params:
        n = np.concatenate(
            [rng.geometric(0.05, 3000) - 1, rng.integers(0, 511, 2000), [0, 510, 510, 0]]
        )
        stream, _ = encode(n, code, p)
        assert np.array_equal(decode(stream, n.size, code, p, use_numba=use_numba), n)


@pytest.mark.parametrize(
    "code,p",
    [
        (Code.GOLOMB, 1),
        (Code.GOLOMB, 3),
        (Code.GOLOMB, 64),
        (Code.EXPGOLOMB, 0),
        (Code.EXPGOLOMB, 3),
    ],
)
def test_numba_loop_as_python(code, p):
    """The function compiled by numba, run as plain Python
    (checks the numba variant's logic even without numba installed)."""
    n = np.array([0, 1, 2, 5, 17, 510, 0, 63, 64, 65, 300])
    stream, _ = encode(n, code, p)
    bits = np.unpackbits(np.frombuffer(stream, np.uint8))
    result = np.zeros(n.size, dtype=np.int64)
    if code == Code.GOLOMB:
        b, c = golomb_params(p)
        assert decode_golomb_loop(bits, n.size, p, b, c, result) >= 0
    else:
        assert decode_expgolomb_loop(bits, n.size, p, result) >= 0
    assert np.array_equal(result, n)


def test_med_restore_loop_as_python():
    """The numba variant of the MED restoring loop, run as plain Python."""
    rng = np.random.default_rng(3)
    x = rng.integers(0, 256, (9, 13)).astype(np.int64)
    e = x - predict(x, Predictor.MED)
    result = np.zeros_like(x)
    restore_med_loop(e, result)
    assert np.array_equal(result, x)


def test_edge_cases():
    # m = 1 and the largest value 510 (511-bit unary codeword)
    n = np.array([510, 0, 510])
    s, bits = encode(n, Code.GOLOMB, 1)
    assert bits == 511 + 1 + 511
    assert np.array_equal(decode(s, 3, Code.GOLOMB, 1), n)
    # empty sequence
    s, bits = encode(np.zeros(0, dtype=np.int64), Code.GOLOMB, 5)
    assert bits == 0 and s == b""
    assert decode(s, 0, Code.GOLOMB, 5).size == 0
    # single symbol
    s, _ = encode(np.array([7]), Code.EXPGOLOMB, 2)
    assert decode(s, 1, Code.EXPGOLOMB, 2).tolist() == [7]


def test_truncated_stream():
    n = np.arange(100)
    s, _ = encode(n, Code.GOLOMB, 3)
    with pytest.raises(ValueError):
        decode(s[: len(s) // 2], n.size, Code.GOLOMB, 3)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        encode(np.array([1]), Code.GOLOMB, 0)
    with pytest.raises(ValueError):
        encode(np.array([1]), Code.EXPGOLOMB, -1)
    with pytest.raises(ValueError):
        encode(np.array([-1]), Code.GOLOMB, 4)


def test_signed_mapping():
    e = np.arange(-255, 256)
    m = to_unsigned(e)
    assert sorted(m.tolist()) == list(range(511))
    assert to_unsigned(np.array([0, -1, 1, -2, 2])).tolist() == [0, 1, 2, 3, 4]
    assert np.array_equal(to_signed(m), e)


def test_auto_m():
    # Lecture, slide 41: for rho = 0.9 the optimal m = 7 (mean = 9).
    assert auto_m(9.0) == 7
    assert auto_m(1.0) == 1  # rho = 0.5 -> unary code
    assert auto_m(0.0) == 1
    # Gallager and Van Voorhis condition: rho^m + rho^(m+1) <= 1 < rho^m + rho^(m-1)
    for mu in (0.5, 2, 4, 9, 19, 49, 120):
        rho = mu / (1 + mu)
        m = auto_m(mu)
        assert rho**m + rho ** (m + 1) <= 1 + 1e-12 < rho**m + rho ** (m - 1)


def test_auto_m_minimises_expected_length():
    for mu in (1, 4, 9, 19, 49):
        m = auto_m(mu)
        best = expected_length(Code.GOLOMB, m, mu)
        assert all(
            best <= expected_length(Code.GOLOMB, mm, mu) + 1e-9 for mm in range(1, 4 * m + 4)
        )


def test_header():
    header = Header(Code.EXPGOLOMB, 3, Mode.DIFF, Predictor.MED, 0, 262144, b"P5\n512 512\n255\n")
    data = header.to_bytes()
    assert len(data) == 21 + 15
    decoded, pos = Header.from_bytes(data + b"\x00")
    assert decoded == header and pos == len(data)
    with pytest.raises(ValueError):
        Header.from_bytes(b"XXXX" + data[4:])
