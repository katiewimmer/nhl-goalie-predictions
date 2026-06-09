# Data

This folder holds the data products of the pipeline. None of these files are
committed to the repository (see `.gitignore`) because they are large and fully
reproducible from the public NHL Stats API.

## What lives here

| File / folder | Produced by | Description |
|---|---|---|
| `raw/pbp_<season>.csv` | `src/data_collection.py` | One CSV of flattened play-by-play events per season. |
| `combined_pbp.parquet` | `src/data_loader.py` | All seasons concatenated and filtered to relevant events. Cached for speed. |
| `training_vectors.csv` | `src/build_features.py` | The model-ready table: one row per (game, goalie), pre-game features plus the `goals_against` target. |

## How to regenerate

```bash
# 1. Pull play-by-play for the configured seasons (slow — thousands of API calls)
python -m src.data_collection

# 2. Build the leak-free feature table and write training_vectors.csv
python -m src.build_features
```

The raw pull covers the 2019–2023 seasons (regular season + playoffs), about
6,500 games and millions of events, and takes a while. Each season is cached,
so a re-run skips seasons already downloaded.

## Don't want to wait?

For trying out the modeling code and figures without the full download, generate
a synthetic stand-in with the same schema:

```bash
python -m src.generate_synthetic_data --rows 13000
```

The synthetic data is **illustrative only** and must not be used to draw
conclusions about real goaltenders. The real results are in
`docs/Final_Report.pdf`.
