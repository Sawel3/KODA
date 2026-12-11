"""Analiza danych wejściowych: histogramy, entropia, długość oczekiwana.

Entropia liczona jest tu niezależnie od kodera, z histogramu danych.

Użycie:
  python analiza.py <plik.pgm> [<plik.pgm> ...] [--tryb raw|center|diff] [--pred left|med]
                    [--histogramy <katalog>]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import wspolne as w


def histogram(ciag: np.ndarray) -> np.ndarray:
    """Liczba wystąpień wartości 0..max."""
    return np.bincount(np.asarray(ciag, dtype=np.int64).ravel())


def entropia(ciag: np.ndarray) -> float:
    """H = -sum p_i log2 p_i, p_i = n_i / N  [bit/symbol]."""
    licz = histogram(np.asarray(ciag, dtype=np.int64) - int(np.min(ciag)))
    p = licz[licz > 0] / licz.sum()
    return float(-(p * np.log2(p)).sum())


def tryb_domyslny(nazwa_pliku: str) -> str:
    """Tryb z planu pomiarów: geometr/uniform -> raw, laplace/normal -> center,
    pozostałe (obrazy) -> diff."""
    n = os.path.basename(nazwa_pliku).lower()
    if n.startswith(("geometr", "uniform")):
        return "raw"
    if n.startswith(("laplace", "normal")):
        return "center"
    return "diff"


def opis_pliku(sciezka: str, tryb: str, pred: str = "left") -> dict:
    """Statystyki danych surowych i ciągu kodowanego."""
    obraz = w.wczytaj_pgm(sciezka)
    surowe = obraz.piksele.ravel()
    ciag, c = w.przygotuj(obraz.piksele, w.TRYBY[tryb], w.PREDYKTORY[pred])
    sr = float(ciag.mean())
    return {
        "plik": os.path.basename(sciezka),
        "tryb": tryb,
        "pred": pred if tryb == "diff" else "-",
        "c": c,
        "N": int(ciag.size),
        "H_surowe": entropia(surowe),
        "H_kodowane": entropia(ciag),
        "srednia_kodowanego": sr,
        "maks_kodowanego": int(ciag.max()),
        "m_auto": w.auto_m(sr),
        "k_auto": w.auto_k(sr),
        "ciag": ciag,
        "surowe": surowe,
    }


def rysuj_histogramy(opis: dict, katalog: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    h1 = histogram(opis["surowe"])
    a1.bar(np.arange(h1.size), h1, width=1.0, color="#4C72B0")
    a1.set_title(f"{opis['plik']}: dane surowe, H = {opis['H_surowe']:.3f} bit")
    a1.set_xlabel("wartość piksela")
    a1.set_ylabel("liczba wystąpień")
    h2 = histogram(opis["ciag"])
    a2.bar(np.arange(h2.size), h2, width=1.0, color="#DD8452")
    tytul = opis["tryb"] + (f", {opis['pred']}" if opis["tryb"] == "diff" else "")
    a2.set_title(f"ciąg kodowany ({tytul}), H = {opis['H_kodowane']:.3f} bit")
    a2.set_xlabel("wartość kodowana n")
    gorna = int(np.searchsorted(np.cumsum(h2), 0.999 * h2.sum())) + 1
    a2.set_xlim(-0.5, max(gorna, 10) + 0.5)
    fig.tight_layout()
    os.makedirs(katalog, exist_ok=True)
    tryb_nazwa = opis["tryb"] + (f"_{opis['pred']}" if opis["tryb"] == "diff" else "")
    sciezka = os.path.join(katalog, f"hist_{os.path.splitext(opis['plik'])[0]}_{tryb_nazwa}.png")
    fig.savefig(sciezka, dpi=120)
    plt.close(fig)
    return sciezka


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Histogramy i entropia plików testowych")
    ap.add_argument("pliki", nargs="+")
    ap.add_argument("--tryb", choices=sorted(w.TRYBY), default=None,
                    help="domyślnie wg nazwy pliku (jak w planie pomiarów)")
    ap.add_argument("--pred", choices=sorted(w.PREDYKTORY), default="left")
    ap.add_argument("--histogramy", metavar="KATALOG", default=None,
                    help="zapisz wykresy histogramów do katalogu")
    a = ap.parse_args(argv)

    print(f"{'plik':18s} {'tryb':10s} {'H_sur':>7s} {'H_kod':>7s} {'średnia':>8s} "
          f"{'m_auto':>6s} {'L(m_auto)':>9s} {'k_auto':>6s} {'L(k_auto)':>9s}")
    for p in a.pliki:
        tryb = a.tryb or tryb_domyslny(p)
        o = opis_pliku(p, tryb, a.pred)
        lm = w.dlugosci_golomb(o["ciag"], o["m_auto"]).mean()
        lk = w.dlugosci_expgolomb(o["ciag"], o["k_auto"]).mean()
        tr = tryb + (f"/{a.pred}" if tryb == "diff" else "")
        print(f"{o['plik']:18s} {tr:10s} {o['H_surowe']:7.3f} {o['H_kodowane']:7.3f} "
              f"{o['srednia_kodowanego']:8.2f} {o['m_auto']:6d} {lm:9.3f} "
              f"{o['k_auto']:6d} {lk:9.3f}")
        if a.histogramy:
            rysuj_histogramy(o, a.histogramy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
