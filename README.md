<div align="center">

# 📰 Fake News Classifier

**System wykrywania dezinformacji w tekstach, oparty na sieci neuronowej w PyTorch**

Ocenia tekst, artykuł z adresu URL lub plik i podaje, czy wygląda na fake news, wraz z uzasadnieniem.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence-Transformers-FFB000?style=flat-square)

</div>

---

## O projekcie

Projekt łączy klasyfikator MLP z prostą architekturą agentową. Model szacuje prawdopodobieństwo, że tekst jest
fałszywy, a kolejne moduły korygują wynik na podstawie cech tekstu i lokalnej bazy dowodów.

- **Dwa rodzaje modeli**: na cechach językowych (`v1`, `v2`, `v3`) i na embeddingach zdań (`liar2`, `wiki_fact`)
- **Trzy źródła tekstu**: wklejona treść, adres URL lub plik
- **Weryfikacja offline**: wyszukiwanie podobnych twierdzeń w lokalnym korpusie (TF-IDF)
- **Uzasadnienie** pokazujące, co wpłynęło na decyzję
- **Interfejs graficzny** (Tkinter) oraz tryb wiersza poleceń
- **Cały proces w jednym programie**: przygotowanie danych, trening, metryki i wykresy

## Jak to działa

```mermaid
flowchart LR
    A["Tekst / URL / plik"] --> B["Fetcher<br/>pobiera i czyści tekst"]
    B --> C["Analyzer<br/>cechy lub embedding + MLP"]
    B --> D["Verifier<br/>szuka dowodów w korpusie"]
    C --> E["Arbiter<br/>łączy sygnały"]
    D -. opcjonalnie .-> E
    E --> F["TRUE / FAKE NEWS<br/>+ uzasadnienie"]
```

| Moduł | Zadanie |
|---|---|
| **Fetcher** | Pobiera treść i usuwa zbędne elementy strony |
| **Analyzer** | Zamienia tekst na liczby i uruchamia sieć neuronową |
| **Verifier** | Znajduje najbardziej podobne twierdzenia o znanej etykiecie |
| **Arbiter** | Koryguje wynik modelu i podejmuje decyzję (domyślny próg 0,5) |

<details>
<summary><b>Cechy językowe i budowa sieci</b></summary>

<br/>

Modele `v1`–`v3` korzystają z czterech cech:

| Cecha | Znaczenie |
|:-:|---|
| C1 | Liczba słów |
| C2 | Liczba znaków `!` i `?` na słowo |
| C3 | Udział wielkich liter |
| C4 | Różnorodność słownictwa (TTR) |

Modele `liar2` i `wiki_fact` zamiast nich używają 384-wymiarowego embeddingu z `all-MiniLM-L6-v2`.

Sieć ma trzy warstwy ukryte (64, 32 i 16 neuronów), każda z BatchNorm, GELU i Dropout 0,3.
Trening trwa 200 epok: AdamW, CosineAnnealingLR i funkcja straty BCEWithLogits.

</details>

## Wyniki

Metryki na zbiorach testowych. Klasą pozytywną jest fake news.

| Model | Dane | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|:-:|:-:|:-:|:-:|:-:|
| **`v1`** | syntetyczne, mały szum | **0,750** | 0,750 | 0,758 | 0,754 | **0,837** |
| `v2` | syntetyczne, średni szum | 0,656 | 0,642 | 0,612 | 0,627 | 0,760 |
| `v3` | syntetyczne, duży szum | 0,639 | 0,622 | 0,600 | 0,611 | 0,695 |
| `liar2` | rzeczywiste wypowiedzi | 0,667 | 0,716 | 0,851 | 0,778 | 0,548 |
| `wiki_fact` | rzeczywiste wypowiedzi | 0,667 | 0,679 | 0,973 | 0,800 | 0,624 |

![Krzywe ROC i Precision-Recall modelu v1](Dokumentacja/figures/v1_n02_o20_s10/3_roc_pr_curves.png)

<div align="center"><sub>Krzywe ROC i Precision-Recall dla modelu <code>v1</code></sub></div>

### Jak czytać te wyniki

- **Modele `v1`–`v3` uczyły się na danych syntetycznych**, czyli na wygenerowanych cechach, a nie na prawdziwych artykułach. Ich wyniki nie mówią, jak poradzą sobie z prawdziwymi tekstami.
- **Modele embeddingowe zbyt często odpowiadają „fake”.** W zbiorze testowym (108 tekstów) fałszywe stanowią 68,5%, więc sama stała odpowiedź „fake” dałaby accuracy 0,685. Dlatego lepiej patrzeć na ROC-AUC niż na F1.
- **To projekt edukacyjny.** Wynik programu nie zastępuje sprawdzenia informacji w wiarygodnych źródłach.

## Uruchomienie

### Wymagania

- Python 3.10 lub nowszy
- karta **NVIDIA z obsługą CUDA** (bez niej program się nie uruchomi)

### 1. Instalacja

```powershell
git clone https://github.com/Jakub-Borowik/Jakub_Borowik-ProjektAI.git
cd Jakub_Borowik-ProjektAI
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Zainstaluj PyTorch w wersji CUDA, korzystając z komendy z [pytorch.org](https://pytorch.org/get-started/locally/), a potem pozostałe biblioteki:

```powershell
pip install numpy scikit-learn matplotlib seaborn sentence-transformers requests beautifulsoup4
```

### 2. Interfejs graficzny

Wytrenowane modele są w repozytorium, więc trening nie jest potrzebny.

```powershell
python Kod_Zrodlowy/main.py
```

Wybierz model, wklej tekst albo adres URL i uruchom klasyfikację.

### 3. Wiersz poleceń

```powershell
python Kod_Zrodlowy/main.py --mode agent --agent-tag liar2 --agent-type text --agent-input "Treść do sprawdzenia"
```

Parametr `--agent-type` przyjmuje też `url` i `file`.

> [!NOTE]
> Jeśli strona zablokuje pobieranie, program spróbuje pobrać ją przez zewnętrzną usługę `r.jina.ai`, która pozna wtedy podany adres.

### 4. Baza dowodów (opcjonalnie)

Ta komenda tworzy lokalny korpus z LIAR2. Interfejs graficzny użyje go automatycznie, a w trybie `agent` trzeba dodać `--agent-verify`.

```powershell
python Kod_Zrodlowy/main.py --mode etl_liar --liar-dir Kod_Zrodlowy/Datasets/liar2-main/liar2 --liar-train train.csv --liar-valid valid.csv --liar-test test.csv --text-field statement --dataset-dir data/evidence --min-chars 40
```

## Trening

<details>
<summary><b>Modele na cechach językowych (v1, v2, v3)</b></summary>

<br/>

```powershell
python Kod_Zrodlowy/main.py --mode train
```

</details>

<details>
<summary><b>Model embeddingowy na LIAR2</b></summary>

<br/>

```powershell
python Kod_Zrodlowy/main.py --mode train_liar --liar-dir Kod_Zrodlowy/Datasets/liar2-main/liar2 --liar-train train.csv --liar-valid valid.csv --liar-test test.csv --text-field statement --embed-tag liar2
```

Domyślnie używane są tylko wypowiedzi mające co najmniej 200 znaków (946 z LIAR2).
Z parametrem `--min-chars 40` zbiór rośnie do 22 432.

</details>

> [!WARNING]
> Trening nadpisuje zapisane modele, metryki i wykresy, a `train_liar` także pliki w `data/processed`.

## Struktura projektu

```text
Jakub_Borowik-ProjektAI/
├── Kod_Zrodlowy/
│   ├── main.py           Cały program: dane, trening, agenci, interfejs
│   ├── artifacts/        Wytrenowane modele (.pt)
│   └── Datasets/         Zbiór LIAR2 i mapowanie etykiet
├── data/processed/       Dane przygotowane do treningu
└── Dokumentacja/
    ├── main.pdf          Pełne sprawozdanie
    ├── metryki_*.txt     Metryki modeli
    └── figures/          Wykresy
```

📄 Szczegóły opisuje [sprawozdanie z projektu](Dokumentacja/main.pdf).

## Dane

Projekt korzysta ze zbioru [LIAR2](Kod_Zrodlowy/Datasets/liar2-main/README.md) (licencja Apache 2.0).
Etykiety `true` i `mostly-true` oznaczają prawdę, a `half-true`, `barely-true`, `false` i `pants-fire` fake news.

## Kontrybutorzy

<div align="center">

| [<img src="https://github.com/Jakub-Borowik.png" width="90" alt="Jakub Borowik"/>](https://github.com/Jakub-Borowik) | [<img src="https://github.com/claude.png" width="90" alt="Claude"/>](https://github.com/claude) |
|:-:|:-:|
| **[Jakub Borowik](https://github.com/Jakub-Borowik)** | **[Claude](https://github.com/claude)** |
| Autor projektu | Współautor README |

Projekt zaliczeniowy z przedmiotu *Projekt AI*, Politechnika Bydgoska, 2026

</div>
