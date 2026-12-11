"""Dekoder Golomba / wykładniczego Golomba (projekt KODA nr 4).

Użycie:
  python dekoder.py <plik_we> <plik.pgm> [--numba]

Wszystkie informacje potrzebne do dekodowania (kod, parametr, tryb, predyktor,
przesunięcie, liczba symboli, nagłówek PGM) są w pliku skompresowanym.
"""
from __future__ import annotations

import argparse
import sys
import time

import wspolne as w


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dekoder Golomba i wykładniczego Golomba")
    ap.add_argument("wejscie", help="plik skompresowany")
    ap.add_argument("wyjscie", help="odtworzony plik PGM")
    ap.add_argument("--numba", action="store_true",
                    help="dekoduj pętlą kompilowaną przez numba (musi być zainstalowana)")
    a = ap.parse_args(argv)

    t0 = time.perf_counter()
    try:
        with open(a.wejscie, "rb") as f:
            dane = f.read()
        nag, poz = w.Naglowek.z_bajtow(dane)
        ciag = w.dekoduj(dane[poz:], nag.liczba_symboli, nag.kod, nag.param,
                         uzyj_numba=a.numba)
        wys, szer = w.wymiary_z_naglowka(nag.naglowek_pgm, nag.liczba_symboli)
        if wys * szer != nag.liczba_symboli:
            raise ValueError("liczba symboli nie zgadza się z wymiarami obrazu")
        piksele = w.odtworz(ciag, nag.tryb, nag.pred, nag.przesuniecie, wys, szer,
                            uzyj_numba=a.numba)
        with open(a.wyjscie, "wb") as f:
            f.write(nag.naglowek_pgm)
            f.write(piksele.tobytes())
    except (OSError, ValueError, RuntimeError) as e:
        print(f"dekoder: błąd: {e}", file=sys.stderr)
        return 1
    czas = time.perf_counter() - t0
    print(f"symbole={nag.liczba_symboli} kod={w.NAZWY_KODOW[nag.kod]} param={nag.param} "
          f"tryb={w.NAZWY_TRYBOW[nag.tryb]} czas={czas:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
