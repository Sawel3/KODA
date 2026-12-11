"""Wspólny moduł kodera i dekodera (projekt KODA nr 4).

Zawiera:
  * odczyt i zapis plików PGM (P5, 8 bitów),
  * przygotowanie danych: tryby raw / center / diff, predyktory left / med,
    odwzorowanie liczb ze znakiem na liczby nieujemne,
  * kod Golomba rzędu m i wykładniczy kod Golomba rzędu k
    (długości słów, kodowanie wektorowe w NumPy, dekodowanie),
  * dobór parametru w trybie auto,
  * nagłówek pliku skompresowanego (21 bajtów).

Konwencja słów kodowych jak w wykładzie KODA:
  * Golomb: iloraz q unarnie jako q jedynek zakończonych zerem, reszta kodem
    dwójkowym obciętym,
  * Exp-Golomb: z zer, potem x = n + 2^k zapisane dwójkowo (zaczyna się od 1).
Bity zapisywane są od najstarszego bitu bajtu, ostatni bajt dopełniany zerami.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Stałe formatu
# ---------------------------------------------------------------------------

ZNACZNIK = b"KGL1"          # identyfikator formatu i wersja
KOD_GOLOMB = 0
KOD_EXPGOLOMB = 1
KODY = {"golomb": KOD_GOLOMB, "expgolomb": KOD_EXPGOLOMB}
NAZWY_KODOW = {v: k for k, v in KODY.items()}

TRYB_RAW, TRYB_CENTER, TRYB_DIFF = 0, 1, 2
TRYBY = {"raw": TRYB_RAW, "center": TRYB_CENTER, "diff": TRYB_DIFF}
NAZWY_TRYBOW = {v: k for k, v in TRYBY.items()}

PRED_LEFT, PRED_MED = 0, 1
PREDYKTORY = {"left": PRED_LEFT, "med": PRED_MED}
NAZWY_PREDYKTOROW = {v: k for k, v in PREDYKTORY.items()}

# znacznik(4) kod(1) parametr(4) tryb+predyktor(1) przesunięcie(1)
# liczba symboli(8) długość nagłówka PGM(2)  -> razem 21 bajtów
FORMAT_NAGLOWKA = ">4sBIBBQH"
DLUGOSC_NAGLOWKA = struct.calcsize(FORMAT_NAGLOWKA)
assert DLUGOSC_NAGLOWKA == 21

MAKS_M = 1 << 24            # ograniczenia parametrów (wystarczają z zapasem)
MAKS_K = 24
WARTOSC_POCZATKOWA = 128    # predykcja pierwszego piksela obrazu


# ---------------------------------------------------------------------------
# PGM
# ---------------------------------------------------------------------------

@dataclass
class Obraz:
    piksele: np.ndarray      # uint8, kształt (wysokość, szerokość)
    naglowek: bytes          # oryginalny nagłówek PGM (pusty dla pliku surowego)


def wczytaj_pgm(sciezka: str) -> Obraz:
    """Wczytuje 8-bitowy PGM (P5). Plik bez nagłówka P5 traktowany jest jako
    ciąg bajtów (obraz 1 x N), żeby koder działał też dla dowolnych danych."""
    with open(sciezka, "rb") as f:
        dane = f.read()
    if not dane.startswith(b"P5"):
        return Obraz(np.frombuffer(dane, dtype=np.uint8).reshape(1, -1).copy(), b"")

    pola: list[bytes] = []
    i = 2
    while len(pola) < 3:
        if i >= len(dane):
            raise ValueError(f"{sciezka}: niepełny nagłówek PGM")
        z = dane[i:i + 1]
        if z.isspace():
            i += 1
        elif z == b"#":                      # komentarz do końca linii
            while i < len(dane) and dane[i:i + 1] not in (b"\n", b"\r"):
                i += 1
        else:
            j = i
            while j < len(dane) and not dane[j:j + 1].isspace():
                j += 1
            pola.append(dane[i:j])
            i = j
    i += 1                                   # pojedynczy biały znak po maxval
    szer, wys, maks = (int(p) for p in pola)
    if maks > 255:
        raise ValueError(f"{sciezka}: obsługiwane są tylko obrazy 8-bitowe (maxval={maks})")
    piksele = np.frombuffer(dane, dtype=np.uint8, offset=i)
    if piksele.size != szer * wys:
        raise ValueError(f"{sciezka}: oczekiwano {szer * wys} pikseli, jest {piksele.size}")
    return Obraz(piksele.reshape(wys, szer).copy(), dane[:i])


def wymiary_z_naglowka(naglowek: bytes, liczba_symboli: int) -> tuple[int, int]:
    """Szerokość i wysokość odczytane z kopii nagłówka PGM (dla pliku surowego 1 x N)."""
    if not naglowek:
        return 1, liczba_symboli
    pola = []
    for linia in naglowek[2:].splitlines():
        linia = linia.split(b"#", 1)[0]
        pola.extend(linia.split())
    szer, wys = int(pola[0]), int(pola[1])
    return wys, szer


# ---------------------------------------------------------------------------
# Przygotowanie danych
# ---------------------------------------------------------------------------

def na_nieujemne(e: np.ndarray) -> np.ndarray:
    """M(e) = 2e dla e >= 0, -2e - 1 dla e < 0."""
    e = e.astype(np.int64)
    return np.where(e >= 0, 2 * e, -2 * e - 1)


def ze_znakiem(n: np.ndarray) -> np.ndarray:
    """Odwrotność na_nieujemne."""
    n = n.astype(np.int64)
    return np.where(n % 2 == 0, n // 2, -(n + 1) // 2)


def predykcja(x: np.ndarray, pred: int) -> np.ndarray:
    """Predykcja dla obrazu x (int64, kształt h x w).

    left: lewy sąsiad; w pierwszej kolumnie piksel powyżej; pierwszy piksel 128.
    med:  predyktor medianowy z JPEG-LS (a = lewy, b = górny, c = lewy-górny);
          na brzegach brakujący sąsiad zastępowany jak w trybie left.
    """
    h, w = x.shape
    a = np.empty_like(x)                       # lewy (z regułą brzegową)
    a[:, 1:] = x[:, :-1]
    a[1:, 0] = x[:-1, 0]
    a[0, 0] = WARTOSC_POCZATKOWA
    if pred == PRED_LEFT:
        return a
    if pred != PRED_MED:
        raise ValueError("nieznany predyktor")
    b = np.empty_like(x)                       # górny
    b[1:, :] = x[:-1, :]
    b[0, :] = a[0, :]
    c = np.empty_like(x)                       # lewy-górny
    c[1:, 1:] = x[:-1, :-1]
    c[1:, 0] = b[1:, 0]
    c[0, :] = a[0, :]
    mn, mx = np.minimum(a, b), np.maximum(a, b)
    return np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))


def przygotuj(piksele: np.ndarray, tryb: int, pred: int = PRED_LEFT,
              c: int | None = None) -> tuple[np.ndarray, int]:
    """Zamienia piksele na ciąg liczb nieujemnych do zakodowania.

    Zwraca (ciąg int64, przesunięcie c). Przesunięcie domyślnie:
    raw -> najmniejsza wartość w pliku, center -> zaokrąglona średnia.
    """
    x = piksele.astype(np.int64)
    if tryb == TRYB_RAW:
        if c is None:
            c = int(x.min()) if x.size else 0
        v = x - c
        if v.size and v.min() < 0:
            raise ValueError(f"przesunięcie c={c} większe od najmniejszej wartości w pliku")
        return v.ravel(), c
    if tryb == TRYB_CENTER:
        if c is None:
            c = int(np.floor(x.mean() + 0.5)) if x.size else 0
        return na_nieujemne(x - c).ravel(), c
    if tryb == TRYB_DIFF:
        return na_nieujemne(x - predykcja(x, pred)).ravel(), 0
    raise ValueError("nieznany tryb")


def odtworz(ciag: np.ndarray, tryb: int, pred: int, c: int,
            wys: int, szer: int, uzyj_numba: bool = False) -> np.ndarray:
    """Odwrotność przygotuj(): z ciągu liczb nieujemnych odtwarza piksele uint8."""
    v = np.asarray(ciag, dtype=np.int64)
    if tryb == TRYB_RAW:
        x = v + c
    elif tryb == TRYB_CENTER:
        x = ze_znakiem(v) + c
    elif tryb == TRYB_DIFF:
        x = _odtworz_diff(ze_znakiem(v).reshape(wys, szer), pred, uzyj_numba).ravel()
    else:
        raise ValueError("nieznany tryb")
    if x.size and (x.min() < 0 or x.max() > 255):
        raise ValueError("odtworzone wartości poza zakresem 0-255 (uszkodzony plik?)")
    return x.astype(np.uint8).reshape(wys, szer)


def _odtworz_diff(e: np.ndarray, pred: int, uzyj_numba: bool = False) -> np.ndarray:
    h, w = e.shape
    if pred == PRED_LEFT:
        # Pierwsza kolumna: suma skumulowana w dół od 128, potem w każdym
        # wierszu suma skumulowana w prawo.
        x = e.copy()
        x[0, 0] += WARTOSC_POCZATKOWA
        x[:, 0] = np.cumsum(x[:, 0])
        return np.cumsum(x, axis=1)
    if pred == PRED_MED:
        return _odtworz_med(e, uzyj_numba)
    raise ValueError("nieznany predyktor")


def _odtworz_med(e: np.ndarray, uzyj_numba: bool = False) -> np.ndarray:
    """Odtwarzanie dla MED: zależność od sąsiadów wymusza przebieg sekwencyjny
    w wierszu; wiersze liczone kolejno, w wierszu pętla po kolumnach."""
    h, w = e.shape
    x = np.zeros((h, w), dtype=np.int64)
    if uzyj_numba:
        _funkcje_jit()["med"](e.astype(np.int64), x)
    else:
        _odtworz_med_petla(e.astype(np.int64).tolist(), x)
    return x


def _odtworz_med_petla(e: list, x: np.ndarray) -> None:
    h, w = len(e), len(e[0])
    poprz = None
    wynik = []
    for i in range(h):
        ei = e[i]
        wiersz = [0] * w
        for j in range(w):
            if j > 0:
                a = wiersz[j - 1]
            elif i > 0:
                a = poprz[0]
            else:
                a = WARTOSC_POCZATKOWA
            if i == 0:
                p = a
            else:
                b = poprz[j]
                cc = poprz[j - 1] if j > 0 else b
                if cc >= max(a, b):
                    p = min(a, b)
                elif cc <= min(a, b):
                    p = max(a, b)
                else:
                    p = a + b - cc
            wiersz[j] = p + ei[j]
        wynik.append(wiersz)
        poprz = wiersz
    x[:, :] = np.array(wynik, dtype=np.int64)


def _odtworz_med_petla_tablice(e, x):
    """Ta sama pętla na tablicach NumPy (kompilowana przez numba, jeśli jest)."""
    h, w = e.shape
    for i in range(h):
        for j in range(w):
            if j > 0:
                a = x[i, j - 1]
            elif i > 0:
                a = x[i - 1, 0]
            else:
                a = WARTOSC_POCZATKOWA
            if i == 0:
                p = a
            else:
                b = x[i - 1, j]
                cc = x[i - 1, j - 1] if j > 0 else b
                mx = a if a > b else b
                mn = a if a < b else b
                if cc >= mx:
                    p = mn
                elif cc <= mn:
                    p = mx
                else:
                    p = a + b - cc
            x[i, j] = p + e[i, j]


# ---------------------------------------------------------------------------
# Kody: długości słów
# ---------------------------------------------------------------------------

def _parametry_golomba(m: int) -> tuple[int, int]:
    """b = ceil(log2 m), c = 2^b - m (liczba reszt kodowanych na b-1 bitach)."""
    b = (m - 1).bit_length()          # = ceil(log2 m) dla m >= 1
    return b, (1 << b) - m


def dlugosci_golomb(n: np.ndarray, m: int) -> np.ndarray:
    n = np.asarray(n, dtype=np.int64)
    if m == 1:
        return n + 1
    b, c = _parametry_golomba(m)
    q, r = np.divmod(n, m)
    return q + 1 + np.where(r < c, b - 1, b)


def dlugosci_expgolomb(n: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(n, dtype=np.int64) + (1 << k)
    lg = _floor_log2(x)
    return 2 * lg - k + 1


def _floor_log2(x: np.ndarray) -> np.ndarray:
    """floor(log2 x) dla x >= 1, bez błędów zaokrągleń liczb zmiennoprzecinkowych."""
    x = np.asarray(x, dtype=np.int64)
    lg = np.zeros(x.shape, dtype=np.int64)
    y = x.copy()
    for s in (32, 16, 8, 4, 2, 1):
        duze = y >= (1 << s)
        lg += np.where(duze, s, 0)
        y = np.where(duze, y >> s, y)
    return lg


def dlugosci(n: np.ndarray, kod: int, param: int) -> np.ndarray:
    if kod == KOD_GOLOMB:
        return dlugosci_golomb(n, param)
    if kod == KOD_EXPGOLOMB:
        return dlugosci_expgolomb(n, param)
    raise ValueError("nieznany kod")


# ---------------------------------------------------------------------------
# Kodowanie (wektorowo, NumPy)
# ---------------------------------------------------------------------------

def koduj(n: np.ndarray, kod: int, param: int) -> tuple[bytes, int]:
    """Koduje ciąg liczb nieujemnych. Zwraca (bajty strumienia, liczba bitów).

    Każde słowo to: seria `run` jedynek (Golomb) albo zer (Exp-Golomb),
    a po niej `nb` bitów wartości `v` (od najstarszego). W kodzie Golomba
    końcowe zero części unarnej jest najstarszym bitem tej wartości.
    """
    n = np.asarray(n, dtype=np.int64).ravel()
    sprawdz_parametr(kod, param)
    if n.size and n.min() < 0:
        raise ValueError("kodowane mogą być tylko liczby nieujemne")

    if kod == KOD_GOLOMB:
        m = param
        if m == 1:
            run, v, nb = n, np.zeros_like(n), np.ones_like(n)
        else:
            b, c = _parametry_golomba(m)
            run, r = np.divmod(n, m)
            krotka = r < c
            v = np.where(krotka, r, r + c)
            nb = 1 + np.where(krotka, b - 1, b)
        jedynki = True
    else:
        k = param
        x = n + (1 << k)
        lg = _floor_log2(x)
        run, v, nb = lg - k, x, lg + 1
        jedynki = False

    dl = run + nb
    calosc = int(dl.sum())
    start = np.zeros(n.size, dtype=np.int64)
    if n.size:
        np.cumsum(dl[:-1], out=start[1:])
    bity = np.zeros(calosc + 1, dtype=np.int8)

    if jedynki and n.size:
        # Serie jedynek: +1 na początku, -1 za końcem, suma skumulowana.
        sa = run > 0
        bity[start[sa]] += 1
        bity[start[sa] + run[sa]] -= 1
        np.cumsum(bity, out=bity)

    poczatek_v = start + run
    for j in range(int(nb.max()) if n.size else 0):
        ma = nb > j
        przes = nb[ma] - 1 - j
        bity[poczatek_v[ma] + j] = (v[ma] >> przes) & 1

    return np.packbits(bity[:calosc].astype(np.uint8)).tobytes(), calosc


def sprawdz_parametr(kod: int, param: int) -> None:
    if kod == KOD_GOLOMB and not (1 <= param <= MAKS_M):
        raise ValueError(f"m musi być z zakresu 1..{MAKS_M}")
    if kod == KOD_EXPGOLOMB and not (0 <= param <= MAKS_K):
        raise ValueError(f"k musi być z zakresu 0..{MAKS_K}")
    if kod not in NAZWY_KODOW:
        raise ValueError("nieznany kod")


# ---------------------------------------------------------------------------
# Dekodowanie
# ---------------------------------------------------------------------------

_JIT: dict | None = None


def numba_dostepna() -> bool:
    import importlib.util
    return importlib.util.find_spec("numba") is not None


def _funkcje_jit() -> dict:
    """Kompiluje pętle dekodera przez numba (leniwie, tylko na żądanie;
    sam import numby trwa dłużej niż dekodowanie jednego obrazu bez niej)."""
    global _JIT
    if _JIT is None:
        try:
            from numba import njit
        except ImportError as e:
            raise RuntimeError("numba nie jest zainstalowana (pip install numba)") from e
        _JIT = {
            "golomb": njit(cache=True)(_dekoduj_golomb_petla),
            "expgolomb": njit(cache=True)(_dekoduj_expgolomb_petla),
            "med": njit(cache=True)(_odtworz_med_petla_tablice),
        }
    return _JIT


def dekoduj(strumien: bytes, liczba: int, kod: int, param: int,
            uzyj_numba: bool = False) -> np.ndarray:
    """Dekoduje `liczba` symboli ze strumienia bitów."""
    sprawdz_parametr(kod, param)
    if liczba == 0:
        return np.zeros(0, dtype=np.int64)
    bity = np.unpackbits(np.frombuffer(strumien, dtype=np.uint8))
    if uzyj_numba:
        jit = _funkcje_jit()
        wynik = np.zeros(liczba, dtype=np.int64)
        if kod == KOD_GOLOMB:
            b, c = _parametry_golomba(param)
            koniec = jit["golomb"](bity, liczba, param, b, c, wynik)
        else:
            koniec = jit["expgolomb"](bity, liczba, param, wynik)
        if koniec < 0:
            raise ValueError("strumień bitów skończył się przed odczytaniem wszystkich symboli")
        return wynik
    tekst = (bity + 48).tobytes().decode("ascii")   # '0'/'1'
    if kod == KOD_GOLOMB:
        return _dekoduj_golomb_tekst(tekst, liczba, param)
    return _dekoduj_expgolomb_tekst(tekst, liczba, param)


def _blad_konca():
    return ValueError("strumień bitów skończył się przed odczytaniem wszystkich symboli")


def _dekoduj_golomb_tekst(t: str, liczba: int, m: int) -> np.ndarray:
    b, c = _parametry_golomba(m)
    wynik = [0] * liczba
    poz, dlug = 0, len(t)
    znajdz = t.find
    for i in range(liczba):
        z = znajdz("0", poz)                 # koniec części unarnej
        if z < 0:
            raise _blad_konca()
        q = z - poz
        poz = z + 1
        if m == 1:
            r = 0
        else:
            if poz + b - 1 > dlug:
                raise _blad_konca()
            r = int(t[poz:poz + b - 1], 2) if b > 1 else 0
            poz += b - 1
            if r >= c:
                if poz >= dlug:
                    raise _blad_konca()
                r = 2 * r + (t[poz] == "1") - c
                poz += 1
        wynik[i] = q * m + r
    return np.array(wynik, dtype=np.int64)


def _dekoduj_expgolomb_tekst(t: str, liczba: int, k: int) -> np.ndarray:
    wynik = [0] * liczba
    poz, dlug = 0, len(t)
    znajdz = t.find
    przes = 1 << k
    for i in range(liczba):
        j = znajdz("1", poz)                 # pierwsza jedynka kończy prefiks zer
        if j < 0:
            raise _blad_konca()
        dl = (j - poz) + k + 1
        if j + dl > dlug:
            raise _blad_konca()
        wynik[i] = int(t[j:j + dl], 2) - przes
        poz = j + dl
    return np.array(wynik, dtype=np.int64)


def _dekoduj_golomb_petla(bity, liczba, m, b, c, wynik):
    """Wersja dla numba (na tablicy bitów). Zwraca pozycję końca lub -1."""
    poz = 0
    dlug = bity.shape[0]
    for i in range(liczba):
        q = 0
        while poz < dlug and bity[poz] == 1:
            q += 1
            poz += 1
        if poz >= dlug:
            return -1
        poz += 1                              # zero kończące część unarną
        r = 0
        if m > 1:
            if poz + b - 1 > dlug:
                return -1
            for _ in range(b - 1):
                r = 2 * r + int(bity[poz])
                poz += 1
            if r >= c:
                if poz >= dlug:
                    return -1
                r = 2 * r + int(bity[poz]) - c
                poz += 1
        wynik[i] = q * m + r
    return poz


def _dekoduj_expgolomb_petla(bity, liczba, k, wynik):
    poz = 0
    dlug = bity.shape[0]
    for i in range(liczba):
        z = 0
        while poz < dlug and bity[poz] == 0:
            z += 1
            poz += 1
        dl = z + k + 1
        if poz + dl > dlug:
            return -1
        x = 0
        for _ in range(dl):
            x = 2 * x + int(bity[poz])
            poz += 1
        wynik[i] = x - (1 << k)
    return poz



# ---------------------------------------------------------------------------
# Dobór parametru (tryb auto)
# ---------------------------------------------------------------------------

def auto_m(srednia: float) -> int:
    """Optymalne m dla rozkładu geometrycznego o danej średniej
    (Gallager, Van Voorhis): rho = mu / (1 + mu), m = ceil(log(1+rho) / log(1/rho))."""
    if srednia <= 0:
        return 1
    rho = srednia / (1.0 + srednia)
    m = math.ceil(math.log(1.0 + rho) / math.log(1.0 / rho) - 1e-12)
    return int(min(max(m, 1), MAKS_M))


def dlugosc_oczekiwana(kod: int, param: int, srednia: float,
                       maks_n: int | None = None) -> float:
    """Średnia długość słowa dla rozkładu geometrycznego o danej średniej."""
    if srednia <= 0:
        return float(dlugosci(np.array([0]), kod, param)[0])
    rho = srednia / (1.0 + srednia)
    if maks_n is None:  # ogon poniżej 1e-12
        maks_n = int(math.ceil(math.log(1e-12) / math.log(rho))) + 1
    n = np.arange(maks_n, dtype=np.int64)
    p = (1.0 - rho) * rho ** n.astype(np.float64)
    return float((p * dlugosci(n, kod, param)).sum() / p.sum())


def auto_k(srednia: float) -> int:
    """Rząd k Exp-Golomb minimalizujący oczekiwaną długość słowa przy modelu
    geometrycznym o tej samej średniej (brak zamkniętego wzoru)."""
    return int(min(range(MAKS_K + 1),
                   key=lambda k: dlugosc_oczekiwana(KOD_EXPGOLOMB, k, srednia)))


def auto_param(kod: int, ciag: np.ndarray) -> int:
    srednia = float(np.mean(ciag)) if len(ciag) else 0.0
    return auto_m(srednia) if kod == KOD_GOLOMB else auto_k(srednia)


# ---------------------------------------------------------------------------
# Nagłówek pliku skompresowanego
# ---------------------------------------------------------------------------

@dataclass
class Naglowek:
    kod: int
    param: int
    tryb: int
    pred: int
    przesuniecie: int
    liczba_symboli: int
    naglowek_pgm: bytes

    def do_bajtow(self) -> bytes:
        if not 0 <= self.przesuniecie <= 255:
            raise ValueError("przesunięcie musi mieścić się w jednym bajcie")
        if len(self.naglowek_pgm) > 0xFFFF:
            raise ValueError("za długi nagłówek PGM")
        return struct.pack(FORMAT_NAGLOWKA, ZNACZNIK, self.kod, self.param,
                           (self.pred << 4) | self.tryb, self.przesuniecie,
                           self.liczba_symboli, len(self.naglowek_pgm)) + self.naglowek_pgm

    @classmethod
    def z_bajtow(cls, dane: bytes) -> tuple["Naglowek", int]:
        """Zwraca (nagłówek, pozycja początku strumienia bitów)."""
        if len(dane) < DLUGOSC_NAGLOWKA:
            raise ValueError("plik za krótki")
        zn, kod, param, tp, c, liczba, dl_pgm = struct.unpack_from(FORMAT_NAGLOWKA, dane)
        if zn != ZNACZNIK:
            raise ValueError("to nie jest plik utworzony przez koder (zły znacznik)")
        koniec = DLUGOSC_NAGLOWKA + dl_pgm
        if len(dane) < koniec:
            raise ValueError("plik obcięty w nagłówku PGM")
        nag = cls(kod, param, tp & 0x0F, tp >> 4, c, liczba,
                  dane[DLUGOSC_NAGLOWKA:koniec])
        if nag.kod not in NAZWY_KODOW or nag.tryb not in NAZWY_TRYBOW \
                or nag.pred not in NAZWY_PREDYKTOROW:
            raise ValueError("nieprawidłowe pola nagłówka")
        return nag, koniec


# ---------------------------------------------------------------------------
# Pomocnicze
# ---------------------------------------------------------------------------

def entropia(ciag: np.ndarray) -> float:
    """Entropia rzędu 0 [bit/symbol]."""
    ciag = np.asarray(ciag).ravel()
    if ciag.size == 0:
        return 0.0
    licz = np.bincount(ciag.astype(np.int64) - int(ciag.min()))
    p = licz[licz > 0] / ciag.size
    return float(-(p * np.log2(p)).sum())
