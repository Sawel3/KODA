"""Testy kodów: słowa kodowe z tablic z wykładu, długości, bezstratność,
przypadki brzegowe."""
import numpy as np
import pytest

import wspolne as w


def slowo(n: int, kod: int, param: int) -> str:
    """Słowo kodowe pojedynczej liczby jako napis '0'/'1'."""
    strumien, bity = w.koduj(np.array([n]), kod, param)
    return "".join(str(b) for b in np.unpackbits(np.frombuffer(strumien, np.uint8))[:bity])


# Wykład KODA, „Kody przedrostkowe”, slajd 39: słowa kodu Golomba rzędu m = 1..7
# dla i = 0..10 (unarnie jedynki zakończone zerem; kreska oddziela części).
TABLICA_GOLOMBA = {
    1: "0 10 110 1110 11110 111110 1111110 11111110 111111110 1111111110 11111111110",
    2: "0|0 0|1 10|0 10|1 110|0 110|1 1110|0 1110|1 11110|0 11110|1 111110|0",
    3: "0|0 0|10 0|11 10|0 10|10 10|11 110|0 110|10 110|11 1110|0 1110|10",
    4: "0|00 0|01 0|10 0|11 10|00 10|01 10|10 10|11 110|00 110|01 110|10",
    5: "0|00 0|01 0|10 0|110 0|111 10|00 10|01 10|10 10|110 10|111 110|00",
    6: "0|00 0|01 0|100 0|101 0|110 0|111 10|00 10|01 10|100 10|101 10|110",
    7: "0|00 0|010 0|011 0|100 0|101 0|110 0|111 10|00 10|010 10|011 10|100",
}

# Slajd 46: słowa wykładniczego kodu Golomba (k = 0) dla 0..14.
TABLICA_EXPGOLOMBA_0 = ("1 010 011 00100 00101 00110 00111 0001000 0001001 0001010 "
                        "0001011 0001100 0001101 0001110 0001111")

# Slajd 43: kod Rice'a rzędu k dla i = 1..10. Na slajdzie użyto odwrotnej
# konwencji unarnej (zera zakończone jedynką) i numeracji od 1, więc
# porównujemy po zamianie bitów części unarnej i przesunięciu o 1.
TABLICA_RICE = {
    1: "1|0 1|1 01|0 01|1 001|0 001|1 0001|0 0001|1 00001|0 00001|1",
    2: "1|00 1|01 1|10 1|11 01|00 01|01 01|10 01|11 001|00 001|01",
    3: "1|000 1|001 1|010 1|011 1|100 1|101 1|110 1|111 01|000 01|001",
}


@pytest.mark.parametrize("m", sorted(TABLICA_GOLOMBA))
def test_slowa_golomba_z_wykladu(m):
    oczekiwane = [s.replace("|", "") for s in TABLICA_GOLOMBA[m].split()]
    assert [slowo(i, w.KOD_GOLOMB, m) for i in range(11)] == oczekiwane


def test_slowa_expgolomba_z_wykladu():
    oczekiwane = TABLICA_EXPGOLOMBA_0.split()
    assert [slowo(i, w.KOD_EXPGOLOMB, 0) for i in range(15)] == oczekiwane


@pytest.mark.parametrize("k", sorted(TABLICA_RICE))
def test_slowa_rice_z_wykladu(k):
    for i, s in enumerate(TABLICA_RICE[k].split(), start=1):
        unarna, reszta = s.split("|")
        unarna_nasza = unarna.translate(str.maketrans("01", "10"))
        assert slowo(i - 1, w.KOD_GOLOMB, 2 ** k) == unarna_nasza + reszta


def test_przyklady_rice_z_wykladu():
    # Slajd 42: R3(12) = 01 100, R3(19) = 001 011 (konwencja 0..01).
    zamien = str.maketrans("01", "10")
    assert slowo(12, w.KOD_GOLOMB, 8) == "01".translate(zamien) + "100"
    assert slowo(19, w.KOD_GOLOMB, 8) == "001".translate(zamien) + "011"


def test_expgolomb_rzedu_k_przedzialy():
    # Exp-Golomb k: długość 2*floor(log2(n + 2^k)) - k + 1.
    for k in range(6):
        for n in range(300):
            s = slowo(n, w.KOD_EXPGOLOMB, k)
            x = n + 2 ** k
            assert len(s) == 2 * (x.bit_length() - 1) - k + 1
            assert int(s, 2) == x


@pytest.mark.parametrize("kod,params", [
    (w.KOD_GOLOMB, [1, 2, 3, 5, 6, 7, 8, 13, 64, 100, 127, 128, 255, 256, 1000]),
    (w.KOD_EXPGOLOMB, [0, 1, 2, 3, 5, 8, 12]),
])
def test_dlugosci_zgodne_z_koderem(kod, params):
    n = np.arange(0, 600)
    for p in params:
        dl = w.dlugosci(n, kod, p)
        _, bity = w.koduj(n, kod, p)
        assert int(dl.sum()) == bity
        for i in (0, 1, 7, 100, 599):
            assert len(slowo(i, kod, p)) == dl[i]


@pytest.mark.parametrize("numba", [False, True])
@pytest.mark.parametrize("kod,params", [
    (w.KOD_GOLOMB, [1, 2, 3, 4, 5, 7, 12, 64, 100, 129, 256]),
    (w.KOD_EXPGOLOMB, [0, 1, 2, 4, 8, 15]),
])
def test_koduj_dekoduj(kod, params, numba):
    if numba and not w.numba_dostepna():
        pytest.skip("numba nie jest zainstalowana")
    rng = np.random.default_rng(1)
    for p in params:
        n = np.concatenate([rng.geometric(0.05, 3000) - 1, rng.integers(0, 511, 2000),
                            [0, 510, 510, 0]])
        strumien, _ = w.koduj(n, kod, p)
        assert np.array_equal(w.dekoduj(strumien, n.size, kod, p, uzyj_numba=numba), n)


@pytest.mark.parametrize("kod,p", [(w.KOD_GOLOMB, 1), (w.KOD_GOLOMB, 3),
                                   (w.KOD_GOLOMB, 64), (w.KOD_EXPGOLOMB, 0),
                                   (w.KOD_EXPGOLOMB, 3)])
def test_petla_numba_jako_python(kod, p):
    """Ta sama funkcja, którą kompiluje numba, uruchomiona jako zwykły Python
    (sprawdza logikę wersji numba także bez zainstalowanej numby)."""
    n = np.array([0, 1, 2, 5, 17, 510, 0, 63, 64, 65, 300])
    strumien, _ = w.koduj(n, kod, p)
    bity = np.unpackbits(np.frombuffer(strumien, np.uint8))
    wynik = np.zeros(n.size, dtype=np.int64)
    if kod == w.KOD_GOLOMB:
        b, c = w._parametry_golomba(p)
        assert w._dekoduj_golomb_petla(bity, n.size, p, b, c, wynik) >= 0
    else:
        assert w._dekoduj_expgolomb_petla(bity, n.size, p, wynik) >= 0
    assert np.array_equal(wynik, n)


def test_odtwarzanie_med_petla_jako_python():
    """Pętla odtwarzania MED w wersji dla numba, uruchomiona jako zwykły Python."""
    rng = np.random.default_rng(3)
    x = rng.integers(0, 256, (9, 13)).astype(np.int64)
    e = x - w.predykcja(x, w.PRED_MED)
    wynik = np.zeros_like(x)
    w._odtworz_med_petla_tablice(e, wynik)
    assert np.array_equal(wynik, x)


def test_przypadki_brzegowe():
    # m = 1 i największa wartość 510 (słowo unarne 511 bitów)
    n = np.array([510, 0, 510])
    s, bity = w.koduj(n, w.KOD_GOLOMB, 1)
    assert bity == 511 + 1 + 511
    assert np.array_equal(w.dekoduj(s, 3, w.KOD_GOLOMB, 1), n)
    # pusty ciąg
    s, bity = w.koduj(np.zeros(0, dtype=np.int64), w.KOD_GOLOMB, 5)
    assert bity == 0 and s == b""
    assert w.dekoduj(s, 0, w.KOD_GOLOMB, 5).size == 0
    # jeden symbol
    s, _ = w.koduj(np.array([7]), w.KOD_EXPGOLOMB, 2)
    assert w.dekoduj(s, 1, w.KOD_EXPGOLOMB, 2).tolist() == [7]


def test_obciety_strumien():
    n = np.arange(100)
    s, _ = w.koduj(n, w.KOD_GOLOMB, 3)
    with pytest.raises(ValueError):
        w.dekoduj(s[: len(s) // 2], n.size, w.KOD_GOLOMB, 3, uzyj_numba=False)


def test_zle_parametry():
    with pytest.raises(ValueError):
        w.koduj(np.array([1]), w.KOD_GOLOMB, 0)
    with pytest.raises(ValueError):
        w.koduj(np.array([1]), w.KOD_EXPGOLOMB, -1)
    with pytest.raises(ValueError):
        w.koduj(np.array([-1]), w.KOD_GOLOMB, 4)


def test_odwzorowanie_znaku():
    e = np.arange(-255, 256)
    m = w.na_nieujemne(e)
    assert sorted(m.tolist()) == list(range(511))
    assert w.na_nieujemne(np.array([0, -1, 1, -2, 2])).tolist() == [0, 1, 2, 3, 4]
    assert np.array_equal(w.ze_znakiem(m), e)


def test_auto_m():
    # Wykład, slajd 41: dla rho = 0,9 optymalne m = 7 (średnia = 9).
    assert w.auto_m(9.0) == 7
    assert w.auto_m(1.0) == 1      # rho = 0,5 -> kod unarny
    assert w.auto_m(0.0) == 1
    # Warunek Gallagera i Van Voorhisa: rho^m + rho^(m+1) <= 1 < rho^m + rho^(m-1)
    for mu in (0.5, 2, 4, 9, 19, 49, 120):
        rho = mu / (1 + mu)
        m = w.auto_m(mu)
        assert rho ** m + rho ** (m + 1) <= 1 + 1e-12 < rho ** m + rho ** (m - 1)


def test_auto_m_minimalizuje_dlugosc_oczekiwana():
    for mu in (1, 4, 9, 19, 49):
        m = w.auto_m(mu)
        l_auto = w.dlugosc_oczekiwana(w.KOD_GOLOMB, m, mu)
        assert all(l_auto <= w.dlugosc_oczekiwana(w.KOD_GOLOMB, mm, mu) + 1e-9
                   for mm in range(1, 4 * m + 4))


def test_naglowek():
    nag = w.Naglowek(w.KOD_EXPGOLOMB, 3, w.TRYB_DIFF, w.PRED_MED, 0, 262144,
                     b"P5\n512 512\n255\n")
    dane = nag.do_bajtow()
    assert len(dane) == 21 + 15
    odcz, poz = w.Naglowek.z_bajtow(dane + b"\x00")
    assert odcz == nag and poz == len(dane)
    with pytest.raises(ValueError):
        w.Naglowek.z_bajtow(b"XXXX" + dane[4:])
