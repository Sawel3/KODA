"""Automatyzacja pomiarów: koder i dekoder uruchamiane jako osobne procesy
dla pełnej siatki parametrów, wyniki zapisywane do CSV.

Użycie (z katalogu code):
  python eksperymenty.py                       # pełny plan z etapu 2
  python eksperymenty.py --szybko              # mniejsza siatka (sprawdzenie, że działa)
  python eksperymenty.py --pliki ../obrazy_testowe/lena.pgm --m 1-32 --k 0-5

Wyniki:
  wyniki/wyniki.csv        jeden wiersz na (plik, tryb, predyktor, kod, parametr)
  wyniki/podsumowanie.csv  najlepszy parametr i parametr auto dla każdego pliku i kodu
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import glob
import hashlib
import os
import subprocess
import sys
import tempfile
import time

import analiza
import wspolne as w

KATALOG = os.path.dirname(os.path.abspath(__file__))
DANE_DOMYSLNE = [os.path.join(KATALOG, "..", "rozklady_testowe"),
                 os.path.join(KATALOG, "..", "obrazy_testowe")]

KOLUMNY = ["plik", "grupa", "tryb", "pred", "kod", "param", "auto", "N",
           "bajty_we", "bajty_wy", "bity_strumienia", "L_bez_nagl", "L_z_nagl",
           "H_surowe", "H_kodowane", "redundancja", "efektywnosc_proc",
           "stopien_kompresji", "L_model_geom", "t_kod_s", "t_dek_s", "bezstratny"]


def zakres(tekst: str) -> list[int]:
    """'1-16,20,32' -> [1..16, 20, 32]"""
    wynik: list[int] = []
    for czesc in tekst.split(","):
        czesc = czesc.strip()
        if not czesc:
            continue
        if "-" in czesc:
            a, b = czesc.split("-")
            wynik.extend(range(int(a), int(b) + 1))
        else:
            wynik.append(int(czesc))
    return sorted(set(wynik))


def sha256(sciezka: str) -> str:
    with open(sciezka, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def parsuj(linia: str) -> dict:
    return dict(p.split("=", 1) for p in linia.split())


def jeden_pomiar(zadanie: dict, katalog_tmp: str, powtorzenia: int,
                 numba: bool = False) -> dict:
    wej = zadanie["sciezka"]
    baza = f"{os.path.splitext(os.path.basename(wej))[0]}_{zadanie['tryb']}_" \
           f"{zadanie['pred']}_{zadanie['kod']}_{zadanie['param']}"
    skompr = os.path.join(katalog_tmp, baza + ".kgl")
    odtw = os.path.join(katalog_tmp, baza + ".pgm")
    py = sys.executable
    t_kod, t_dek = [], []
    for _ in range(powtorzenia):
        k = subprocess.run([py, os.path.join(KATALOG, "koder.py"), wej, skompr,
                            "--kod", zadanie["kod"], "--param", str(zadanie["param"]),
                            "--tryb", zadanie["tryb"], "--pred", zadanie["pred"]],
                           capture_output=True, text=True)
        if k.returncode != 0:
            raise RuntimeError(f"koder: {k.stderr.strip()} ({baza})")
        d = subprocess.run([py, os.path.join(KATALOG, "dekoder.py"), skompr, odtw,
                            *(["--numba"] if numba else [])],
                           capture_output=True, text=True)
        if d.returncode != 0:
            raise RuntimeError(f"dekoder: {d.stderr.strip()} ({baza})")
        wk, wd = parsuj(k.stdout), parsuj(d.stdout)
        t_kod.append(float(wk["czas"]))
        t_dek.append(float(wd["czas"]))
    bezstratny = sha256(wej) == sha256(odtw)
    bajty_wy = os.path.getsize(skompr)
    for p in (skompr, odtw):
        os.remove(p)

    o = zadanie["opis"]
    n = o["N"]
    param = int(wk["param"])
    bity = int(wk["bity"])
    l_bez = bity / n
    kod = w.KODY[zadanie["kod"]]
    return {
        "plik": o["plik"], "grupa": zadanie["grupa"], "tryb": zadanie["tryb"],
        "pred": o["pred"], "kod": zadanie["kod"], "param": param,
        "auto": int(zadanie["param"] == "auto"), "N": n,
        "bajty_we": os.path.getsize(wej), "bajty_wy": bajty_wy,
        "bity_strumienia": bity,
        "L_bez_nagl": round(l_bez, 5), "L_z_nagl": round(8 * bajty_wy / n, 5),
        "H_surowe": round(o["H_surowe"], 5), "H_kodowane": round(o["H_kodowane"], 5),
        "redundancja": round(l_bez - o["H_kodowane"], 5),
        "efektywnosc_proc": round(100 * o["H_kodowane"] / l_bez, 3),
        "stopien_kompresji": round(os.path.getsize(wej) / bajty_wy, 5),
        "L_model_geom": round(w.dlugosc_oczekiwana(kod, param, o["srednia_kodowanego"]), 5),
        "t_kod_s": round(sum(t_kod) / len(t_kod), 4),
        "t_dek_s": round(sum(t_dek) / len(t_dek), 4),
        "bezstratny": int(bezstratny),
    }


def podsumuj(wiersze: list[dict]) -> list[dict]:
    """Najlepszy parametr (pełne przeszukanie) i parametr auto dla każdej
    kombinacji plik/tryb/predyktor/kod; kod Rice'a = Golomb z m = 2^k."""
    grupy: dict[tuple, list[dict]] = {}
    for r in wiersze:
        klucz = (r["plik"], r["grupa"], r["tryb"], r["pred"])
        grupy.setdefault(klucz, []).append(r)
    wynik = []
    for (plik, grupa, tryb, pred), rr in grupy.items():
        for nazwa in ("golomb", "rice", "expgolomb"):
            if nazwa == "rice":
                siatka = [r for r in rr if r["kod"] == "golomb" and not r["auto"]
                          and r["param"] & (r["param"] - 1) == 0]
            else:
                siatka = [r for r in rr if r["kod"] == nazwa and not r["auto"]]
            if not siatka:
                continue
            auto = next((r for r in rr if r["kod"] == nazwa and r["auto"]), None)
            # najlepszy z siatki; parametr auto też się liczy (siatka może go nie zawierać)
            best = min(siatka + ([auto] if auto else []), key=lambda r: r["bity_strumienia"])
            param_best = best["param"]
            if nazwa == "rice":
                param_best = param_best.bit_length() - 1      # podajemy k
            wynik.append({
                "plik": plik, "grupa": grupa, "tryb": tryb, "pred": pred, "kod": nazwa,
                "H_surowe": best["H_surowe"], "H_kodowane": best["H_kodowane"],
                "param_najlepszy": param_best, "L_najlepsze": best["L_bez_nagl"],
                "param_auto": auto["param"] if auto else "",
                "L_auto": auto["L_bez_nagl"] if auto else "",
                "redundancja": best["redundancja"],
                "efektywnosc_proc": best["efektywnosc_proc"],
                "stopien_kompresji": best["stopien_kompresji"],
                "wszystkie_bezstratne": int(all(r["bezstratny"] for r in siatka)),
            })
    return wynik


def zapisz_csv(sciezka: str, wiersze: list[dict], kolumny: list[str]) -> None:
    with open(sciezka, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=kolumny)
        wr.writeheader()
        wr.writerows(wiersze)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pomiary dla siatki parametrów")
    ap.add_argument("--pliki", nargs="*", default=None,
                    help="pliki PGM (domyślnie ../rozklady_testowe i ../obrazy_testowe)")
    ap.add_argument("--m", default="1-128,256", help="wartości m, np. '1-128,256'")
    ap.add_argument("--k", default="0-8", help="wartości k, np. '0-8'")
    ap.add_argument("--szybko", action="store_true",
                    help="mała siatka: m = 1-16,20,24,32,48,64,96,128, k = 0-8")
    ap.add_argument("--porownawcze", action="store_true",
                    help="dodatkowo tryb raw dla plików normal/laplace i obrazów")
    ap.add_argument("--procesy", type=int, default=os.cpu_count() or 1,
                    help="liczba równoległych pomiarów")
    ap.add_argument("--powtorzenia", type=int, default=1,
                    help="liczba uruchomień do uśrednienia czasu")
    ap.add_argument("--numba", action="store_true", help="dekoder z numba")
    ap.add_argument("--wyniki", default=os.path.join(KATALOG, "wyniki"))
    a = ap.parse_args(argv)

    pliki = a.pliki
    if not pliki:
        pliki = sorted(p for d in DANE_DOMYSLNE for p in glob.glob(os.path.join(d, "*.pgm")))
    if not pliki:
        print("Nie znaleziono plików testowych (podaj --pliki).", file=sys.stderr)
        return 1
    if a.szybko:
        a.m, a.k = "1-16,20,24,32,48,64,96,128", "0-8"
    lista_m, lista_k = zakres(a.m), zakres(a.k)

    # Konfiguracje (plik, tryb, predyktor) wg planu pomiarów z etapu 2.
    konfig = []
    for p in pliki:
        tryb = analiza.tryb_domyslny(p)
        grupa = "obraz" if tryb == "diff" else "rozklad"
        if tryb == "diff":
            konfig += [(p, grupa, "diff", "left"), (p, grupa, "diff", "med")]
        else:
            konfig.append((p, grupa, tryb, "left"))
        if a.porownawcze and tryb in ("diff", "center"):
            konfig.append((p, grupa, "raw", "left"))

    zadania = []
    for p, grupa, tryb, pred in konfig:
        opis = analiza.opis_pliku(p, tryb, pred)
        del opis["ciag"], opis["surowe"]
        for kod, lista in (("golomb", lista_m), ("expgolomb", lista_k)):
            for param in [*lista, "auto"]:
                zadania.append({"sciezka": p, "grupa": grupa, "tryb": tryb, "pred": pred,
                                "kod": kod, "param": param, "opis": opis})

    os.makedirs(a.wyniki, exist_ok=True)
    print(f"{len(konfig)} konfiguracji, {len(zadania)} pomiarów, {a.procesy} równolegle")
    wiersze, bledy = [], 0
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp, \
            cf.ThreadPoolExecutor(max_workers=a.procesy) as ex:
        futury = [ex.submit(jeden_pomiar, z, tmp, a.powtorzenia, a.numba) for z in zadania]
        for i, f in enumerate(cf.as_completed(futury), 1):
            try:
                r = f.result()
                wiersze.append(r)
                if not r["bezstratny"]:
                    bledy += 1
                    print(f"  BŁĄD bezstratności: {r['plik']} {r['kod']} {r['param']}")
            except RuntimeError as e:
                bledy += 1
                print(f"  {e}")
            if i % 50 == 0 or i == len(futury):
                print(f"  {i}/{len(futury)}  ({time.time() - t0:.0f} s)")

    wiersze.sort(key=lambda r: (r["grupa"], r["plik"], r["tryb"], r["pred"], r["kod"],
                                r["auto"], r["param"]))
    zapisz_csv(os.path.join(a.wyniki, "wyniki.csv"), wiersze, KOLUMNY)
    pod = podsumuj(wiersze)
    if pod:
        zapisz_csv(os.path.join(a.wyniki, "podsumowanie.csv"), pod, list(pod[0].keys()))
    print(f"Zapisano {len(wiersze)} wierszy do {a.wyniki}. Błędy: {bledy}.")
    return 0 if bledy == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
