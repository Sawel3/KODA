# KODA, projekt nr 4: kod Golomba i wykładniczy kod Golomba

Koder i dekoder bezstratny dla 8-bitowych plików PGM oraz skrypty do pomiarów,
zgodnie z założeniami z etapu 2.

## Wymagania

- Python 3.9 lub nowszy
- `pip install -r requirements.txt` (NumPy; pandas i Matplotlib do wykresów; pytest do testów)
- opcjonalnie `pip install numba` (dekoder z flagą `--numba`)

Skrypty zakładają taki układ katalogów (domyślne ścieżki do danych testowych):

```
KODA/
  code/               <- ten katalog
  obrazy_testowe/     barbara.pgm, boat.pgm, ...
  rozklady_testowe/   geometr_05.pgm, laplace_10.pgm, ...
```

Wszystkie polecenia uruchamia się z katalogu `code`.

## Koder i dekoder

```
python koder.py <plik.pgm> <plik_wy> --kod golomb|expgolomb --param <m lub k>|auto
                --tryb raw|center|diff [--pred left|med] [--c <przesunięcie>]
python dekoder.py <plik_we> <plik.pgm> [--numba]
```

Przykłady:

```
python koder.py ../obrazy_testowe/lena.pgm lena.kgl --kod golomb --param auto --tryb diff --pred med
python dekoder.py lena.kgl lena_odtw.pgm

python koder.py ../rozklady_testowe/laplace_10.pgm l10.kgl --kod expgolomb --param 3 --tryb center
python dekoder.py l10.kgl l10_odtw.pgm
```

Koder wypisuje jedną linię z wynikiem, np.
`symbole=262144 bity=1212595 param=6 kod=golomb tryb=diff pred=med c=0 bajty_wy=151634 czas=0.0313`.

Tryby przygotowania danych:

| Tryb | Kodowany ciąg | Dla danych |
| --- | --- | --- |
| `raw` | wartość − c (domyślnie c = najmniejsza wartość w pliku) | geometryczne, równomierne |
| `center` | M(wartość − c), c = zaokrąglona średnia | normalne, Laplace'a |
| `diff` | M(błąd predykcji), predyktor `left` lub `med` | obrazy |

M(e) = 2e dla e ≥ 0 oraz −2e − 1 dla e < 0.

Predyktor `left` to lewy sąsiad. W pierwszej kolumnie używany jest piksel powyżej, a dla pierwszego piksela wartość 128. Predyktor `med` to predyktor medianowy z JPEG-LS (sąsiedzi: lewy, górny, lewy-górny).

`--param auto`:

- Golomb: m = ⌈log(1 + ρ) / log(1/ρ)⌉, gdzie ρ = μ / (1 + μ), a μ to średnia kodowanego ciągu.
- Exp-Golomb: k, które minimalizuje oczekiwaną długość słowa przy rozkładzie geometrycznym o tej samej średniej.

### Format pliku skompresowanego

| Pole | Bajty | Zawartość |
| --- | --- | --- |
| znacznik | 4 | `KGL1` |
| kod | 1 | 0 = Golomb, 1 = Exp-Golomb |
| parametr | 4 | m albo k |
| tryb i predyktor | 1 | młodsze 4 bity: tryb (0 raw, 1 center, 2 diff); starsze: predyktor (0 left, 1 med) |
| przesunięcie | 1 | c |
| liczba symboli | 8 | |
| długość nagłówka PGM | 2 | |
| nagłówek PGM | zmienna | kopia oryginalnego nagłówka |
| strumień bitów | zmienna | słowa od najstarszego bitu, ostatni bajt dopełniony zerami |

Stała część nagłówka ma 21 bajtów, wszystkie liczby są zapisane w kolejności big-endian. Dekoder nie potrzebuje żadnego dodatkowego pliku.

Słowa kodowe zapisywane są w konwencji z wykładu:

- Golomb: iloraz jako q jedynek zakończonych zerem, reszta kodem dwójkowym obciętym.
- Exp-Golomb: z zer, potem x = n + 2^k dwójkowo.

## Pliki

| Plik | Zawartość |
| --- | --- |
| `wspolne.py` | wspólny moduł: PGM, predykcja, kody, zapis i odczyt bitów, dobór parametru, nagłówek |
| `koder.py`, `dekoder.py` | dwie odrębne aplikacje, wymieniają dane tylko przez plik |
| `analiza.py` | histogramy, entropia (liczona niezależnie od kodera), parametry auto |
| `eksperymenty.py` | pełna siatka parametrów: koder i dekoder jako osobne procesy, kontrola SHA-256, wyniki w CSV |
| `porownaj_numba.py` | czasy kodowania i dekodowania bez numby i z numbą, w procesie i dla całego `dekoder.py` |
| `wykresy.py` | wykresy L(m), L(k), zestawienia redundancji, histogramy |
| `tests/` | testy pytest |

## Pomiary

```
python analiza.py ../rozklady_testowe/*.pgm ../obrazy_testowe/*.pgm   # entropie i parametry auto
python eksperymenty.py --szybko          # mała siatka, ok. 2–3 min
python eksperymenty.py                   # pełny plan z etapu 2: m = 1..128 i 256, k = 0..8
python wykresy.py --histogramy
```

Na Windowsie zamiast `*.pgm` trzeba podać nazwy plików albo użyć `eksperymenty.py` (sam znajduje pliki w katalogach testowych).

`eksperymenty.py` zapisuje:

- `wyniki/wyniki.csv`: jeden wiersz na plik, tryb, predyktor, kod i parametr. Kolumny: L bez nagłówka i z nagłówkiem, H danych surowych i kodowanych, redundancja, efektywność, stopień kompresji, długość oczekiwana z modelu geometrycznego, czasy, bezstratność.
- `wyniki/podsumowanie.csv`: najlepszy parametr (pełne przeszukanie) i parametr auto dla kodu Golomba, Rice'a (m = 2^k) i Exp-Golomb.

Porównanie czasów bez numby i z numbą (wymaga `pip install numba`, bez niej mierzy tylko wariant bez numby):

```
python porownaj_numba.py
```

Opcje `eksperymenty.py`:

- `--porownawcze`: dodaje tryb raw dla plików normal/laplace i obrazów.
- `--powtorzenia N`: uśrednia czasy z N uruchomień.
- `--procesy N`: liczba równoległych pomiarów.
- `--m`, `--k`: własna siatka parametrów, np. `--m 1-32,64`.

## Testy

```
python -m pytest -q
```

Testy obejmują:

- słowa kodowe z tablic z wykładu (Golomb m = 1..7, Rice k = 1..3, Exp-Golomb k = 0),
- zgodność długości słów ze wzorami,
- koder i dekoder jako osobne procesy na obrazach syntetycznych we wszystkich trybach,
- przypadki brzegowe: m = 1 z wartością 510, m niebędące potęgą dwójki, pusty ciąg, jeden symbol, obcięty strumień, błędny plik,
- wszystkie 16 plików testowych z parametrem auto (gdy katalogi z danymi są obok `code`).

Testy wersji z numbą są pomijane, jeśli numba nie jest zainstalowana.
