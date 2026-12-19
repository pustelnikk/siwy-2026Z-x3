# audiosanity: testy poprawności map atrybucji dla klasyfikatorów audio

Projekt SIWY 2026Z, X3: *Do audio explanations pass the tests that image explanations failed?*
Autorzy: Mariusz Pakulski, Filip Misztal, Paweł Łasica.

Pakiet uruchamia na modelu audio zestaw testów znanych z wizji komputerowej:

| test | moduł | pytanie |
|---|---|---|
| model randomization | `checks/randomization.py` | czy mapa się zmienia, gdy kolejne warstwy (od wyjścia) dostają losowe wagi? Kaskadowo lub pojedynczo (`checks.randomization.modes`) |
| time-shift equivariance | `checks/shift.py` | czy mapa przesuniętego klipu to przesunięta mapa? |
| gain / resample / codec invariance | `checks/invariance.py` | czy mapa jest odporna na zmiany, które nie powinny zmieniać decyzji? Plus dokładny test Kindermansa: wejście przesunięte o stałą, skompensowane biasem pierwszej warstwy (`checks.invariance.input_shifts`, AST) |
| loudness confound | `checks/loudness.py` | czy mapa po prostu odwzorowuje log-spektrogram / onsety? |
| agreement | `checks/agreement.py` | czy różne metody wskazują to samo? |

Każdy test ma wbudowaną **losową próbę kontrolną**: to samo porównanie wykonane między dwoma
*różnymi* klipami. Każdy wynik jest raportowany dla każdej kombinacji **normalizacji** mapy
(`raw`, `abs`, `abs_max`, `max_abs`) i **miary podobieństwa** (`spearman`, `pearson`, `ssim`, `topk`),
bo werdykt randomizacji zależy od obu tych wyborów. Przedziały ufności są liczone metodą bootstrap.

Design proposal: [docs/design_proposal.md](docs/design_proposal.md) · Analiza literatury: [docs/literature.md](docs/literature.md) · Notatki z postępów: [docs/notes/](docs/notes/)

## Instalacja

Wymagane: [uv](https://docs.astral.sh/uv/) oraz opcjonalnie [just](https://github.com/casey/just)
(`uv tool install rust-just`). Na Windows/Linux instalowany jest torch z CUDA 12.8; działa też bez GPU.

```bash
uv sync                          # tworzy .venv z zależnościami (także dev: pytest, ruff)
uv run audiosanity download esc50   # ~600 MB do data/raw/ESC-50-master
uv run audiosanity download sonics --split test --n-per-class 150   # próbka SONICS, zob. niżej
```

## Użycie

```bash
just smoke                                   # 4 klipy, ok. 30 s na GPU: sprawdza, czy wszystko działa
just run configs/pilot.yaml                  # pilot: AST + ESC-50, 50 klipów, 4 metody, 5 testów
just train-head                              # głowica ESC-50 na zamrożonym AST -> checkpoints/ast_esc50 (~4 min)
just run configs/ast_esc50.yaml              # bateria na AST z głowicą ESC-50, klipy z foldu testowego 5
just sonics --split train --n-per-class 250  # pobranie próbki SONICS (też valid, test)
just train-head configs/ast_sonics_head.yaml # głowica real/fake na zamrożonym AST -> checkpoints/ast_sonics
just run configs/ast_sonics.yaml             # bateria na AST z głowicą SONICS, utwory ze splitu test
just run configs/pilot.yaml data.n_clips=10 attribution.methods=[saliency]   # nadpisanie configu
just verdicts results/<przebieg>             # przelicz werdykty pass/fail (np. verdict.margin=0.1)
just test                                    # testy jednostkowe (małe losowe modele, bez pobierania)
just lint / just fmt                         # ruff
just tb                                      # TensorBoard nad katalogiem results/
uv run audiosanity methods                   # lista modeli, metod, testów i miar
```

Bez `just`: `uv run audiosanity run configs/pilot.yaml data.n_clips=10`.

Każdy przebieg tworzy `results/<name>_<data>/`:

| plik | zawartość |
|---|---|
| `config.yaml` | pełny rozwiązany config (można go uruchomić ponownie) |
| `predictions.csv` | klipy, wyjaśniana klasa, wynik modelu |
| `maps.npz` | oryginalne mapy atrybucji, `(n_clips, T, F)` per metoda |
| `results.csv` | wszystkie porównania na poziomie klipu (format długi) |
| `summary.csv` | średnie + 95% CI per test / metoda / warunek / normalizacja / miara |
| `verdicts.csv` | werdykt pass / fail / inconclusive / skip (loudness: effect / no_effect) per test / metoda / warunek / normalizacja / miara |
| `verdicts.md` | tabela test × metoda dla głównej normalizacji i miary (`verdict.*` w configu) |
| `figures/<test>.png` | wykres per test (linia przerywana = próba kontrolna) |
| `tb/` | logi TensorBoard |

## Reguła pass / fail (`verdicts.py`)

Dla każdego klipu liczona jest różnica `d = wartość − odniesienie`, a z bootstrapu po klipach
95% przedział średniej `[lo, hi]`. Margines `m` (domyślnie 0,05 w skali miary) określa, jaka różnica
jest pomijalna.

| test | odniesienie | oczekiwanie | pass | fail |
|---|---|---|---|---|
| randomization | kontrola (inny klip) | mapa nie bardziej podobna niż kontrola | `hi ≤ m` | `lo > m` |
| shift, invariance | podobieństwo wyników modelu* | mapa zmienia się nie bardziej niż decyzja | `lo ≥ −m` | `hi < −m` |
| loudness (diagnoza) | kontrola | czy mapa śledzi energię sygnału | `no_effect`: `−m ≤ lo, hi ≤ m` | `effect`: `lo > m` lub `hi < −m` |
| agreement | kontrola | metody zgodne bardziej niż przypadkowo | `lo > m` | `hi ≤ m` |

Loudness jest diagnozą, a nie werdyktem: śledzenie energii nie musi być błędem wyjaśnienia (zdarzenia
dźwiękowe są głośne), dlatego wynik to `effect` / `no_effect`. Pozostałe przypadki to `inconclusive`,
a brak danych to `skip`. Pass wymaga więc dowodu, a nie
tylko braku istotnej różnicy. W tabeli `verdicts.md` randomizacja jest oceniana na w pełni
zrandomizowanym modelu (ostatni krok kaskady); w pozostałych testach wystarczy jeden przegrany
warunek, żeby test był `fail (k/n)`.

\* Korelacja Spearmana wektorów wyników wszystkich klas przed i po zmianie (`model_similarity`
w `results.csv`), zgodnie z kartą projektu: naruszenie porównujemy ze zmianą predykcji modelu.
Porównywalna tylko z miarami korelacyjnymi (spearman, pearson); dla ssim/topk werdykt to `skip`.

## Model ESC-50: głowica na zamrożonym backbone

Publiczny checkpoint AST to tagger AudioSet (527 klas). Żeby wyjaśniać model, który rozwiązuje
ESC-50, `audiosanity train-head` podmienia głowicę na 50-klasową i trenuje tylko ją; wagi backbone
zostają zamrożone (linear probing). Podział na foldy ESC-50:

| foldy | rola |
|---|---|
| 1–3 | trening głowicy (5 okien 4 s z każdego klipu jako augmentacja) |
| 4 | wybór epoki (najlepsza dokładność walidacyjna) |
| 5 | test; bateria (`configs/ast_esc50.yaml`, `data.folds: [5]`) wyjaśnia tylko te klipy |

Okna mają tę samą długość co w baterii (4 s ze środka klipu). Wynik w `checkpoints/ast_esc50/`
(poza gitem): checkpoint HF ładowany jak każdy inny (`model.checkpoint`), `metrics.json`,
`predictions_test.csv`, logi TensorBoard. Wynik z 13.12 (seed 0): dokładność 99,0% / 94,7% / 90,7%
(trening / walidacja / test).

## Zbiór SONICS

[SONICS](https://huggingface.co/datasets/awsaf49/sonics) (Rahman i in., ICLR 2025; licencja
CC BY-NC 4.0) to ok. 97 tys. utworów: prawdziwe oraz wygenerowane przez Suno i Udio. Split `test`
zawiera też generatory niewidziane w treningu (udio-30s, chirp-v3, chirp-v2-xxl-alpha). Cały zbiór
jest dużo większy, niż potrzeba, dlatego `audiosanity download sonics` pobiera zrównoważoną losową
próbkę jednego splitu (`--split`, `--n-per-class`, `--seed`):

- utwory wygenerowane: pojedyncze pliki mp3 czytane bezpośrednio z archiwów zip na Hugging Face
  (bez pobierania 32 GB);
- utwory prawdziwe: zbiór udostępnia tylko identyfikatory YouTube (zgodnie z instrukcją autorów
  pobieramy ścieżkę audio przez `yt-dlp`, dekodowaną potem przez PyAV). Filmy niedostępne są
  pomijane i zapisywane w `unavailable.txt`.

Kolejne wywołania dopobierają brakujące utwory, a loader używa wszystkiego, co jest lokalnie
w `data/raw/sonics`. Z utworu wczytywany jest tylko środek (`data.max_seconds`, domyślnie 10 s),
a bateria bierze z niego okno `clip_seconds` jak dla ESC-50. Klipy są wybierane naprzemiennie
real/fake (`data.split`, `data.n_clips`).

`train-head` działa dla SONICS tak samo jak dla ESC-50, na oficjalnych splitach
train / valid / test (tylko pobrane utwory), z głowicą 2-klasową `real` / `fake`.

Uwaga: prawdziwe utwory (zmasterowane, z YouTube) są średnio wyraźnie głośniejsze od
wygenerowanych. Detektor może się nauczyć tej różnicy zamiast cech generatora; warto to
uwzględnić przy interpretacji (test loudness).

## Struktura

```
configs/                YAML z eksperymentami (schemat i wartości domyślne: src/audiosanity/config.py)
src/audiosanity/
  config.py             schemat configu (dataclasses + OmegaConf)
  data.py               pobieranie ESC-50, wybór klipów, okna ze środka klipu, dekodowanie audio
  sonics.py             próbka SONICS: fake'i z zipów na HF, prawdziwe utwory z YouTube
  models/               interfejs AudioClassifier + wrappery AST i wav2vec2 (HF)
  verdicts.py           reguła pass/fail i tabela werdyktów
  heads.py              trening głowicy zadania na zamrożonym backbone (train-head)
  attribution.py        metody atrybucji (Captum) i explain(): fala -> mapa na siatce czas x częstotliwość
  transforms.py         gain, resampling, kodek (MP3/OGG przez libsndfile, z wyrównaniem opóźnienia)
  measures.py           normalizacje, miary podobieństwa, bootstrap
  checks/               po jednym module na test + wspólny CheckContext
  pipeline.py           uruchomienie eksperymentu i zapis wyników
  plotting.py, cli.py
tests/                  pytest, małe losowo zainicjalizowane modele
docs/                   design proposal
data/raw/               surowe dane, tylko do odczytu (poza gitem)
results/                wyniki przebiegów (poza gitem)
checkpoints/            wytrenowane modele z train-head (poza gitem)
```

### Wspólna siatka map

Każdy model rzutuje atrybucję na siatkę `(T, F)` o skoku `hop_length` próbek (10 ms dla 16 kHz):
AST ma 128 pasm mel, a model falowy (wav2vec2) ma `F = 1`, czyli sumę atrybucji próbek w ramce.
Ramka `k` zaczyna się od próbki `k * hop_length`, więc przesunięcie audio o `k` ramek przesuwa mapę
dokładnie o `k` ramek. Analizowane okno (`data.clip_seconds`) jest wycinane ze **środka** klipu,
co eliminuje padding w teście przesunięcia.

## Jak rozszerzać

- **Nowy model**: podklasa `AudioClassifier` (`features`, `forward`, `to_grid`, `reference`,
  `layer_groups`, `from_pretrained`) zarejestrowana w `models/__init__.py:REGISTRY`.
  Do tego metoda `tiny()` i parametr w `tests/conftest.py`, żeby testy objęły nowy model.
- **Nowa metoda atrybucji**: funkcja w `attribution.py` dodana do `METHODS`. Jeśli nie da się jej
  zastosować do danej architektury, para trafia do `UNAVAILABLE` i w wynikach jest oznaczona jako
  *unavailable* (nie jako *fail*).
- **Nowy test**: moduł w `checks/` z `NAME` i `run(ctx) -> list[dict]`, zarejestrowany w
  `checks/__init__.py`. Do porównań i próby kontrolnej służą `ctx.compare(...)` i `ctx.control(...)`.

## Konwencje

- Formatowanie i lint: `ruff` (długość linii 110). Przed commitem: `just fmt && just test`.
- Commity: [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, ...).
- Konfiguracja tylko w `configs/`, bez stałych w kodzie. `data/raw` jest tylko do odczytu.
