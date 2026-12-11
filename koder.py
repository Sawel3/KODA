"""Koder Golomba / wykładniczego Golomba (projekt KODA nr 4).

Użycie:
  python koder.py <plik.pgm> <plik_wy> --kod golomb|expgolomb --param <m lub k>|auto
                  --tryb raw|center|diff [--pred left|med] [--c <przesunięcie>]

Na standardowe wyjście wypisuje jedną linię z wynikiem w postaci klucz=wartość
(wykorzystywaną przez eksperymenty.py).
"""
from __future__ import annotations

import argparse
import sys
import time

import wspolne as w


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Koder Golomba i wykładniczego Golomba")
    ap.add_argument("wejscie", help="plik wejściowy (PGM P5, 8 bitów)")
    ap.add_argument("wyjscie", help="plik skompresowany")
    ap.add_argument("--kod", choices=sorted(w.KODY), required=True)
    ap.add_argument("--param", required=True,
                    help="m (Golomb) albo k (Exp-Golomb), lub 'auto'")
    ap.add_argument("--tryb", choices=sorted(w.TRYBY), default="raw")
    ap.add_argument("--pred", choices=sorted(w.PREDYKTORY), default="left",
                    help="predyktor dla trybu diff")
    ap.add_argument("--c", type=int, default=None,
                    help="przesunięcie dla trybów raw/center (domyślnie: minimum / średnia)")
    a = ap.parse_args(argv)

    t0 = time.perf_counter()
    try:
        obraz = w.wczytaj_pgm(a.wejscie)
        kod, tryb, pred = w.KODY[a.kod], w.TRYBY[a.tryb], w.PREDYKTORY[a.pred]
        ciag, c = w.przygotuj(obraz.piksele, tryb, pred, a.c)
        param = w.auto_param(kod, ciag) if a.param == "auto" else int(a.param)
        strumien, bity = w.koduj(ciag, kod, param)
        nag = w.Naglowek(kod, param, tryb, pred if tryb == w.TRYB_DIFF else 0,
                         c, int(ciag.size), obraz.naglowek)
        with open(a.wyjscie, "wb") as f:
            f.write(nag.do_bajtow())
            f.write(strumien)
    except (OSError, ValueError) as e:
        print(f"koder: błąd: {e}", file=sys.stderr)
        return 1
    czas = time.perf_counter() - t0

    print(f"symbole={ciag.size} bity={bity} param={param} kod={a.kod} tryb={a.tryb} "
          f"pred={a.pred if tryb == w.TRYB_DIFF else '-'} c={c} "
          f"bajty_wy={w.DLUGOSC_NAGLOWKA + len(obraz.naglowek) + len(strumien)} "
          f"czas={czas:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
