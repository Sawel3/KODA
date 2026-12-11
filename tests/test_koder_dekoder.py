"""Testy całego toru: koder i dekoder uruchamiane jako osobne procesy,
plik odtworzony musi być identyczny bajt po bajcie z wejściowym."""
import glob
import os
import subprocess
import sys

import numpy as np
import pytest

import wspolne as w

KATALOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DANE = [os.path.join(KATALOG, "..", "rozklady_testowe"),
        os.path.join(KATALOG, "..", "obrazy_testowe")]


def uruchom(skrypt, *argumenty):
    r = subprocess.run([sys.executable, os.path.join(KATALOG, skrypt), *argumenty],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def zapisz_pgm(sciezka, piksele, komentarz=False):
    h, wd = piksele.shape
    nag = b"P5\n" + (b"# test\n" if komentarz else b"") + f"{wd} {h}\n255\n".encode()
    with open(sciezka, "wb") as f:
        f.write(nag + piksele.astype(np.uint8).tobytes())


def obrazy_syntetyczne():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:37, 0:53]
    gladki = (100 + 60 * np.sin(xx / 7) * np.cos(yy / 5) + rng.normal(0, 3, xx.shape))
    return {
        "gladki": np.clip(gladki, 0, 255).astype(np.uint8),
        "losowy": rng.integers(0, 256, (20, 31)).astype(np.uint8),
        "skrajne": np.tile(np.array([[0, 255], [255, 0]], np.uint8), (8, 9)),
        "staly": np.full((5, 6), 200, np.uint8),
        "wiersz": rng.integers(0, 256, (1, 40)).astype(np.uint8),
        "kolumna": rng.integers(0, 256, (40, 1)).astype(np.uint8),
    }


@pytest.mark.parametrize("nazwa", list(obrazy_syntetyczne()))
@pytest.mark.parametrize("kod,param", [("golomb", "1"), ("golomb", "5"), ("golomb", "16"),
                                       ("golomb", "auto"), ("expgolomb", "0"),
                                       ("expgolomb", "3"), ("expgolomb", "auto")])
@pytest.mark.parametrize("tryb,pred", [("raw", "left"), ("center", "left"),
                                       ("diff", "left"), ("diff", "med")])
def test_bezstratnosc_syntetyczne(tmp_path, nazwa, kod, param, tryb, pred):
    we = tmp_path / "we.pgm"
    zapisz_pgm(we, obrazy_syntetyczne()[nazwa], komentarz=(nazwa == "gladki"))
    uruchom("koder.py", str(we), str(tmp_path / "x.kgl"), "--kod", kod, "--param", param,
            "--tryb", tryb, "--pred", pred)
    uruchom("dekoder.py", str(tmp_path / "x.kgl"), str(tmp_path / "wy.pgm"))
    assert (tmp_path / "wy.pgm").read_bytes() == we.read_bytes()


def test_plik_bez_naglowka_pgm(tmp_path):
    we = tmp_path / "dane.bin"
    we.write_bytes(bytes(range(256)) * 3)
    uruchom("koder.py", str(we), str(tmp_path / "x.kgl"), "--kod", "golomb",
            "--param", "auto", "--tryb", "diff")
    uruchom("dekoder.py", str(tmp_path / "x.kgl"), str(tmp_path / "wy.bin"))
    assert (tmp_path / "wy.bin").read_bytes() == we.read_bytes()


def test_rozmiar_pliku_wyjsciowego(tmp_path):
    we = tmp_path / "we.pgm"
    piks = obrazy_syntetyczne()["gladki"]
    zapisz_pgm(we, piks)
    out = uruchom("koder.py", str(we), str(tmp_path / "x.kgl"), "--kod", "golomb",
                  "--param", "7", "--tryb", "diff")
    wyn = dict(p.split("=") for p in out.split())
    dl_pgm = len(b"P5\n53 37\n255\n")
    assert (tmp_path / "x.kgl").stat().st_size == 21 + dl_pgm + (int(wyn["bity"]) + 7) // 8


def test_bledny_plik_skompresowany(tmp_path):
    (tmp_path / "zly.kgl").write_bytes(b"to nie jest plik kodera")
    r = subprocess.run([sys.executable, os.path.join(KATALOG, "dekoder.py"),
                        str(tmp_path / "zly.kgl"), str(tmp_path / "wy.pgm")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "błąd" in r.stderr


PLIKI_TESTOWE = sorted(p for d in DANE for p in glob.glob(os.path.join(d, "*.pgm")))


@pytest.mark.skipif(not PLIKI_TESTOWE, reason="brak katalogów z plikami testowymi")
@pytest.mark.parametrize("sciezka", PLIKI_TESTOWE, ids=os.path.basename)
def test_pliki_testowe_auto(tmp_path, sciezka):
    import analiza
    tryb = analiza.tryb_domyslny(sciezka)
    for kod in ("golomb", "expgolomb"):
        for pred in (("left", "med") if tryb == "diff" else ("left",)):
            uruchom("koder.py", sciezka, str(tmp_path / "x.kgl"), "--kod", kod,
                    "--param", "auto", "--tryb", tryb, "--pred", pred)
            uruchom("dekoder.py", str(tmp_path / "x.kgl"), str(tmp_path / "wy.pgm"))
            with open(sciezka, "rb") as f:
                assert (tmp_path / "wy.pgm").read_bytes() == f.read()
