# Predicting NHL Goaltender Performance

A machine-learning approach to one of hockey's nightly decisions: **which goaltender should start, and how many goals are they likely to allow?** This project predicts goals allowed in a given NHL game using only information available *before* the puck drops — recent form, workload, and the strength of the opposing offense.

> *Katie Wimmer, Sam Sieloff, Nick Borchich & Kevin Taffou — School of Data Science and Society (MADS), University of North Carolina at Chapel Hill.*
> Full write-up: [`docs/Final_Report.pdf`](docs/Final_Report.pdf).

---

## Why this problem

Traditional goaltender metrics like Goals Against Average and save percentage give a basic read on performance, but they ignore the difficulty of the matchup, how rested a goalie is, and game context like home ice or playoff pressure. A goalie with a strong GAA may simply have faced weaker opponents. This project builds features that account for those factors and weigh recent games more heavily than old ones.

The core idea: instead of using raw season averages, build a **recency-weighted, leak-free feature vector** for both the goaltender and the opposing team, then predict goals allowed from those pre-game features.

## What the models find

Hockey scoring is genuinely noisy — most games land near the league average of ~2.75 goals. No model predicts the exact total reliably, but they consistently capture the right *range*:

| Model | Task | Key result |
|---|---|---|
| Linear Regression | Predict exact goals (selected features) | MSE ≈ 2.47; within ±1 goal ≈ 63.5% |
| Random Forest | Predict exact goals (all features) | MSE ≈ 2.56; within ±1 goal ≈ 63.4% |
| Multinomial Logistic | Classify into six goal bins | within ±1 bin ≈ 63.6% |

Errors concentrate in *adjacent* bins, so the models reliably identify the general tier of performance even when they can't pinpoint the exact number. Over an 82-game season, even a small systematic edge compounds. (Figures above are from the report; see it for full discussion.)

> **Note on scope.** The original project also included a pairwise goalie-comparison model. It is intentionally omitted from this repository.

## Repository layout

```
nhl_goalie_prediction/
├── src/
│   ├── config.py                  # paths, seasons, weighting params, constants
│   ├── data_collection.py         # pull play-by-play from the NHL Stats API
│   ├── data_loader.py             # combine season CSVs, filter events
│   ├── goalie_features.py         # leak-free recency-weighted goalie features
│   ├── opponent_features.py       # leak-free recency-weighted opponent features
│   ├── build_training_data.py     # join goalie + opponent into training vectors
│   ├── build_features.py          # orchestrates the full feature pipeline
│   ├── models.py                  # elastic net, regression, binned classification
│   ├── visualize_results.py       # generate result figures
│   └── generate_synthetic_data.py # synthetic stand-in so the repo runs offline
├── notebooks/
│   ├── 01_feature_engineering.ipynb  # explains the recency-weighting & no-leakage design
│   └── 02_results.ipynb              # runs the models and renders the figures
├── data/        # data products (git-ignored) — see data/README.md
├── figures/     # generated result figures — see figures/README.md
├── docs/        # the final report PDF
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick start

```bash
git clone <your-repo-url>
cd nhl_goalie_prediction
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

### Option A — run it offline with synthetic data (fastest)

The full NHL pull takes a while, so to see the modeling and figures immediately:

```bash
python -m src.generate_synthetic_data --rows 13000
python -m src.visualize_results
```

Then open `notebooks/02_results.ipynb`. The synthetic data shares the real
schema but is **illustrative only**.

### Option B — reproduce from real NHL data

```bash
# 1. Pull play-by-play for the configured seasons (slow; results are cached)
python -m src.data_collection

# 2. Build the leak-free feature table -> data/training_vectors.csv
python -m src.build_features

# 3. Train models and render figures
python -m src.visualize_results
```

## How the pipeline works

1. **Collect** (`data_collection.py`). Walks the NHL schedule endpoint week by week to gather game IDs, then pulls play-by-play for each game and flattens the nested JSON into one row per event (shot type, on-ice strength, rink coordinates, goalie, shooter, score state). Requests retry with exponential backoff; each season is cached to a CSV.

2. **Combine & filter** (`data_loader.py`). Concatenates all seasons, applies compact dtypes, and drops events with no goalie/offense signal (faceoffs, stoppages, shootouts).

3. **Engineer features** (`goalie_features.py`, `opponent_features.py`). For each (goalie, game) and (team, game), compute that game's save/shooting percentages split by strength, period, twelve five-minute windows, eleven shot types, and high-danger location. Then summarize each entity's prior games into a pre-game vector using two recency-weighting schemes:
   - **Exponentially-weighted mean (EWM)** — smooth long-run form (`halflife = 30` games).
   - **10-game rolling mean** — sharp recent form.

   Crucially, **features for game *N* use only games *1…N-1***, so there is no data leakage. The target (`goals_against`) is the only value drawn from the current game.

4. **Build training vectors** (`build_training_data.py`). Joins each goalie row to the pre-game offensive profile of the team they faced, adds home/away, and writes `training_vectors.csv`.

5. **Model** (`models.py`). Splits **chronologically** (earliest 80% train, latest 20% test) to prevent look-ahead bias, selects features with Elastic Net, then fits Linear Regression, Random Forest, and a binned multinomial Logistic Regression.

6. **Visualize** (`visualize_results.py`). Renders the figures in `figures/`.

## Data source

Play-by-play data comes from the public NHL Stats API (`api-web.nhle.com/v1`), covering the 2019–2023 seasons (regular season + playoffs). The five-season window balances data volume against era drift in league-wide scoring.

## License

MIT — see [`LICENSE`](LICENSE).
