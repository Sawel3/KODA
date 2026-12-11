"""Porównanie czasów kodowania i dekodowania bez numby i z numbą.

Użycie (z katalogu code):
  python porownaj_numba.py                  # wszystkie pliki testowe
  python porownaj_numba.py --powtorzenia 7 --pliki ../obrazy_testowe/lena.pgm

Mierzone są dwie rzeczy:
  1. W jednym procesie (mediana z N powtórzeń, bez wczytywania pliku):
     - kodowanie (koder nie używa numby, ten sam kod NumPy w obu wariantach),
     - dekodowanie = odczyt strumienia bitów + odtworzenie pikseli,
       osobno bez numby i z numbą (po rozgrzaniu, czyli bez czasu kompilacji).
  2. Cały proces dekoder.py uruchomiony z linii poleceń (mediana z N),
     bez i z flagą --numba; to obejmuje start Pythona i import numby,
     czyli czas, który faktycznie widać w eksperymenty.py.
Czas jednorazowej kompilacji numby (lub wczytania jej z cache) podawany jest osobno.

Wynik: tabela na ekranie i wyniki/czasy_numba.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

import analiza
import wspolne as w

KATALOG = os.path.dirname(os.path.abspath(__file__))
DANE = [os.path.join(KATALOG, "..", "rozklady_testowe"),
        os.path.join(KATALOG, "..", "obrazy_testowe")]


def mediana_czasu(f, powt: int) -> float:
    t = []
    for _ in range(powt):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def dekoduj_calosc(strumien, nag, wys, szer, numba):
    ciag = w.dekoduj(strumien, nag.liczba_symboli, nag.kod, nag.param, uzyj_numba=numba)
    return w.odtworz(ciag, nag.tryb, nag.pred, nag.przesuniecie, wys, szer, uzyj_numba=numba)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Czasy kodowania i dekodowania bez/z numbą")
    ap.add_argument("--pliki", nargs="*", default=None)
    ap.add_argument("--powtorzenia", type=int, default=5)
    ap.add_argument("--bez-procesow", action="store_true",
                    help="pomiń pomiar całego procesu dekoder.py")
    ap.add_argument("--wyniki", default=os.path.join(KATALOG, "wyniki"))
    a = ap.parse_args(argv)

    pliki = a.pliki or sorted(p for d in DANE for p in glob.glob(os.path.join(d, "*.pgm")))
    if not pliki:
        print("Brak plików testowych (podaj --pliki).", file=sys.stderr)
        return 1
    jest_numba = w.numba_dostepna()
    if jest_numba:
        t0 = time.perf_counter()
        w._funkcje_jit()
        # pierwsze wywołanie każdej funkcji = kompilacja albo wczytanie z cache
        s, _ = w.koduj(np.arange(50), w.KOD_GOLOMB, 3)
        w.dekoduj(s, 50, w.KOD_GOLOMB, 3, uzyj_numba=True)
        s, _ = w.koduj(np.arange(50), w.KOD_EXPGOLOMB, 1)
        w.dekoduj(s, 50, w.KOD_EXPGOLOMB, 1, uzyj_numba=True)
        w.odtworz(np.zeros(16, np.int64), w.TRYB_DIFF, w.PRED_MED, 0, 4, 4, uzyj_numba=True)
        print(f"Import numby i kompilacja (lub odczyt z cache): {time.perf_counter() - t0:.2f} s")
    else:
        print("Numba nie jest zainstalowana: mierzę tylko wariant bez numby "
              "(pip install numba, potem uruchom ponownie).")

    wiersze = []
    naglowek = (f"{'plik':16s} {'konfig':9s} {'kod':9s} {'param':>5s} {'kod.[ms]':>8s} "
                f"{'dek.bez[ms]':>11s} {'dek.numba[ms]':>13s} {'x':>5s} "
                f"{'proc.bez[ms]':>12s} {'proc.numba[ms]':>14s}")
    print(naglowek)
    with tempfile.TemporaryDirectory() as tmp:
        for p in pliki:
            tryb = analiza.tryb_domyslny(p)
            for pred in (("left", "med") if tryb == "diff" else ("left",)):
                obraz = w.wczytaj_pgm(p)
                wys, szer = obraz.piksele.shape
                ciag, c = w.przygotuj(obraz.piksele, w.TRYBY[tryb], w.PREDYKTORY[pred])
                for nazwa_kodu in ("golomb", "expgolomb"):
                    kod = w.KODY[nazwa_kodu]
                    param = w.auto_param(kod, ciag)
                    def kodowanie():
                        cg, _ = w.przygotuj(obraz.piksele, w.TRYBY[tryb], w.PREDYKTORY[pred])
                        return w.koduj(cg, kod, param)
                    t_kod = mediana_czasu(kodowanie, a.powtorzenia)
                    strumien, _ = w.koduj(ciag, kod, param)
                    nag = w.Naglowek(kod, param, w.TRYBY[tryb],
                                     w.PREDYKTORY[pred] if tryb == "diff" else 0,
                                     c, ciag.size, obraz.naglowek)
                    wynik = dekoduj_calosc(strumien, nag, wys, szer, False)
                    assert np.array_equal(wynik, obraz.piksele)
                    t_bez = mediana_czasu(lambda: dekoduj_calosc(strumien, nag, wys, szer, False),
                                          a.powtorzenia)
                    t_nb = None
                    if jest_numba:
                        wynik = dekoduj_calosc(strumien, nag, wys, szer, True)
                        assert np.array_equal(wynik, obraz.piksele)
                        t_nb = mediana_czasu(lambda: dekoduj_calosc(strumien, nag, wys, szer, True),
                                             a.powtorzenia)

                    tp_bez = tp_nb = None
                    if not a.bez_procesow:
                        plik_k = os.path.join(tmp, "x.kgl")
                        with open(plik_k, "wb") as f:
                            f.write(nag.do_bajtow() + strumien)
                        cmd = [sys.executable, os.path.join(KATALOG, "dekoder.py"), plik_k,
                               os.path.join(tmp, "x.pgm")]
                        uruchom = lambda extra: subprocess.run(cmd + extra, check=True,
                                                               capture_output=True)
                        tp_bez = mediana_czasu(lambda: uruchom([]), a.powtorzenia)
                        if jest_numba:
                            tp_nb = mediana_czasu(lambda: uruchom(["--numba"]), a.powtorzenia)

                    konf = tryb + (f"/{pred}" if tryb == "diff" else "")
                    fmt = lambda t: f"{1000 * t:.1f}" if t is not None else "-"
                    przysp = f"{t_bez / t_nb:.1f}" if t_nb else "-"
                    print(f"{os.path.basename(p):16s} {konf:9s} {nazwa_kodu:9s} {param:5d} "
                          f"{fmt(t_kod):>8s} {fmt(t_bez):>11s} {fmt(t_nb):>13s} {przysp:>5s} "
                          f"{fmt(tp_bez):>12s} {fmt(tp_nb):>14s}")
                    wiersze.append({
                        "plik": os.path.basename(p), "tryb": tryb,
                        "pred": pred if tryb == "diff" else "-", "kod": nazwa_kodu,
                        "param": param, "kodowanie_ms": fmt(t_kod),
                        "dekodowanie_bez_numba_ms": fmt(t_bez),
                        "dekodowanie_numba_ms": fmt(t_nb), "przyspieszenie": przysp,
                        "proces_dekodera_bez_numba_ms": fmt(tp_bez),
                        "proces_dekodera_numba_ms": fmt(tp_nb),
                    })

    os.makedirs(a.wyniki, exist_ok=True)
    sciezka = os.path.join(a.wyniki, "czasy_numba.csv")
    with open(sciezka, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(wiersze[0].keys()))
        wr.writeheader()
        wr.writerows(wiersze)

    def sr(klucz):
        v = [float(r[klucz]) for r in wiersze if r[klucz] != "-"]
        return f"{statistics.mean(v):.1f} ms" if v else "-"
    print("\nŚrednio na plik 512 x 512:")
    print(f"  kodowanie (bez numby w obu wariantach): {sr('kodowanie_ms')}")
    print(f"  dekodowanie bez numby: {sr('dekodowanie_bez_numba_ms')}, "
          f"z numbą: {sr('dekodowanie_numba_ms')}")
    if not a.bez_procesow:
        print(f"  cały proces dekoder.py bez numby: {sr('proces_dekodera_bez_numba_ms')}, "
              f"z --numba: {sr('proces_dekodera_numba_ms')}")
    print(f"Zapisano {sciezka}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
