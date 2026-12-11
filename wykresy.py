"""Wykresy do sprawozdania na podstawie wyniki/wyniki.csv i podsumowanie.csv.

Użycie:
  python wykresy.py [--wyniki wyniki] [--histogramy]

Tworzy w wyniki/wykresy:
  L_<plik>_<tryb>.png   średnia długość bitowa w funkcji m i k, z entropią
  zestawienie_*.png     redundancja L − H najlepszych parametrów dla wszystkich plików
  hist_*.png            histogramy danych surowych i kodowanych (z --histogramy)
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analiza

KATALOG = os.path.dirname(os.path.abspath(__file__))
KOLORY = {"golomb": "#4C72B0", "rice": "#55A868", "expgolomb": "#DD8452",
          "entropia": "#333333"}


def nazwa_konfig(tryb: str, pred: str) -> str:
    return f"{tryb}_{pred}" if tryb == "diff" else tryb


def wykres_parametrow(df: pd.DataFrame, katalog: str) -> None:
    for (plik, tryb, pred), g in df.groupby(["plik", "tryb", "pred"]):
        H = g["H_kodowane"].iloc[0]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)

        gg = g[(g["kod"] == "golomb") & (g["auto"] == 0)].sort_values("param")
        a1.plot(gg["param"], gg["L_bez_nagl"], color=KOLORY["golomb"], lw=1.5,
                label="Golomb")
        rice = gg[(gg["param"] & (gg["param"] - 1)) == 0]
        a1.plot(rice["param"], rice["L_bez_nagl"], "o", color=KOLORY["rice"], ms=5,
                label="Rice (m = 2^k)")
        auto = g[(g["kod"] == "golomb") & (g["auto"] == 1)]
        if len(auto):
            a1.plot(auto["param"], auto["L_bez_nagl"], "v", color="black", ms=8,
                    label=f"auto (m = {int(auto['param'].iloc[0])})")
        a1.axhline(H, color=KOLORY["entropia"], ls="--", lw=1, label=f"entropia {H:.3f}")
        a1.set_xscale("log", base=2)
        a1.set_xlabel("m")
        a1.set_ylabel("średnia długość [bit/symbol]")
        a1.set_title("kod Golomba")
        a1.legend(fontsize=8)

        ge = g[(g["kod"] == "expgolomb") & (g["auto"] == 0)].sort_values("param")
        a2.plot(ge["param"], ge["L_bez_nagl"], "o-", color=KOLORY["expgolomb"],
                label="Exp-Golomb")
        auto = g[(g["kod"] == "expgolomb") & (g["auto"] == 1)]
        if len(auto):
            a2.plot(auto["param"], auto["L_bez_nagl"], "v", color="black", ms=8,
                    label=f"auto (k = {int(auto['param'].iloc[0])})")
        a2.axhline(H, color=KOLORY["entropia"], ls="--", lw=1)
        a2.set_xlabel("k")
        a2.set_title("wykładniczy kod Golomba")
        a2.legend(fontsize=8)

        # Oś Y przycięta do sensownego zakresu (małe m dają bardzo długie słowa).
        najl = min(gg["L_bez_nagl"].min() if len(gg) else H, ge["L_bez_nagl"].min() if len(ge) else H)
        a1.set_ylim(min(H, najl) - 0.3, max(najl + 3, H + 1))
        fig.suptitle(f"{plik} ({nazwa_konfig(tryb, pred)})")
        fig.tight_layout()
        nazwa = f"L_{os.path.splitext(plik)[0]}_{nazwa_konfig(tryb, pred)}.png"
        fig.savefig(os.path.join(katalog, nazwa), dpi=120)
        plt.close(fig)


def zestawienie(pod: pd.DataFrame, katalog: str) -> None:
    """Redundancja L - H najlepszego parametru każdego kodu, dla wszystkich plików."""
    nazwy = {"golomb": "Golomb (najlepsze m)", "rice": "Rice (najlepsze k)",
             "expgolomb": "Exp-Golomb (najlepsze k)"}
    for grupa, g in pod.groupby("grupa"):
        g = g.copy()
        g["etykieta"] = [f"{os.path.splitext(p)[0]}\n{nazwa_konfig(t, r)}"
                         for p, t, r in zip(g["plik"], g["tryb"], g["pred"])]
        etykiety = list(dict.fromkeys(g["etykieta"]))
        x = np.arange(len(etykiety))
        szer = 0.27
        fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(etykiety)), 4.2))
        for i, kod in enumerate(["golomb", "rice", "expgolomb"]):
            vals = []
            for e in etykiety:
                r = g[(g["etykieta"] == e) & (g["kod"] == kod)]
                vals.append(r["L_najlepsze"].iloc[0] - r["H_kodowane"].iloc[0]
                            if len(r) else np.nan)
            ax.bar(x + (i - 1) * szer, vals, szer, color=KOLORY[kod], label=nazwy[kod])
        ax.set_xticks(x)
        ax.set_xticklabels(etykiety, fontsize=8)
        ax.set_ylabel("redundancja L − H [bit/symbol]")
        ax.set_title(f"Strata względem entropii kodowanego ciągu: {grupa}")
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  frameon=False)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(katalog, f"zestawienie_{grupa}.png"), dpi=120)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wykresy wyników")
    ap.add_argument("--wyniki", default=os.path.join(KATALOG, "wyniki"))
    ap.add_argument("--histogramy", action="store_true",
                    help="narysuj też histogramy (czyta pliki PGM wymienione w wynikach)")
    ap.add_argument("--dane", nargs="*", default=[os.path.join(KATALOG, "..", "rozklady_testowe"),
                                                   os.path.join(KATALOG, "..", "obrazy_testowe")],
                    help="katalogi z plikami PGM (dla --histogramy)")
    a = ap.parse_args(argv)

    df = pd.read_csv(os.path.join(a.wyniki, "wyniki.csv"))
    pod = pd.read_csv(os.path.join(a.wyniki, "podsumowanie.csv"))
    katalog = os.path.join(a.wyniki, "wykresy")
    os.makedirs(katalog, exist_ok=True)
    wykres_parametrow(df, katalog)
    zestawienie(pod, katalog)
    if a.histogramy:
        for (plik, tryb, pred), _ in df.groupby(["plik", "tryb", "pred"]):
            sciezka = next((os.path.join(d, plik) for d in a.dane
                            if os.path.exists(os.path.join(d, plik))), None)
            if sciezka is None:
                print(f"Brak pliku {plik} w katalogach --dane, pomijam histogram.")
                continue
            analiza.rysuj_histogramy(analiza.opis_pliku(sciezka, tryb,
                                                        pred if pred != "-" else "left"),
                                     katalog)
    print(f"Wykresy zapisane w {katalog}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
