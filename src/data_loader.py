"""
Step 2 - Load and combine raw season CSVs into a single clean event table.

Reads every ``data/raw/pbp_<season>.csv`` written by ``data_collection``,
concatenates them into one DataFrame, applies memory-efficient dtypes, and
filters out events that are not relevant to goaltender analysis (faceoffs,
stoppages, shootouts, etc.).

The result is the ``data`` table that all feature-engineering steps build on.
A combined copy is cached to ``data/combined_pbp.parquet`` so that later steps
can skip the concatenation.
"""

from __future__ import annotations

import glob
import os

import pandas as pd

from . import config

# Memory-efficient dtypes for the raw CSV columns.
DTYPES = {
    "game_id": "Int64",
    "season": "Int64",
    "home_team": "category",
    "away_team": "category",
    "period": "Int8",
    "seconds_elapsed": "Int32",
    "event": "category",
    "team": "category",
    "strength": "category",
    "goalie_id": "Int64",
    "shooter_id": "Int64",
    "scoring_player_id": "Int64",
    "shot_type": "category",
    "x_coord": "float32",
    "y_coord": "float32",
    "zone": "category",
    "home_score": "Int8",
    "away_score": "Int8",
    "game_type": "category",
}

# Events that carry no goaltender/offense signal and are dropped.
EVENTS_TO_DROP = [
    "faceoff",
    "stoppage",
    "shootout-complete",
    "failed-shot-attempt",
]


def combine_raw_csvs(raw_dir=config.RAW_DIR) -> pd.DataFrame:
    """Concatenate every ``pbp_<season>.csv`` into one DataFrame.

    Adds a ``season_year`` column derived from each filename so all seasons
    can coexist in a single table.
    """
    csv_files = sorted(glob.glob(os.path.join(str(raw_dir), "pbp_*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No pbp_*.csv files found in {raw_dir}. "
            "Run `python -m src.data_collection` first."
        )

    print(f"Found {len(csv_files)} file(s):")
    for f in csv_files:
        print(f"  {os.path.basename(f)}")

    dfs = []
    for path in csv_files:
        year = int(os.path.basename(path).split("_")[1].split(".")[0])
        df = pd.read_csv(
            path,
            dtype=DTYPES,
            parse_dates=["game_date"],
            low_memory=False,
        )
        df["season_year"] = year
        dfs.append(df)
        print(f"  pbp_{year}.csv  ->  {len(df):,} rows")

    data = pd.concat(dfs, ignore_index=True)

    print(f"\nCombined shape : {data.shape}")
    print(f"Season years   : {sorted(data['season_year'].unique())}")
    print(f"Date range     : {data['game_date'].min()}  ->  {data['game_date'].max()}")
    print(f"Memory usage   : {data.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    return data


def filter_events(data: pd.DataFrame) -> pd.DataFrame:
    """Drop events irrelevant to goalie/offense modeling.

    Keeps shots-on-goal, missed shots, goals, hits, penalties, etc., and
    removes faceoffs, stoppages, and shootout artifacts.
    """
    print("Size before filtering:", data.shape)
    print("\nEvents before:")
    print(data["event"].value_counts())

    data = data[~data["event"].isin(EVENTS_TO_DROP)].copy()

    print("\nSize after filtering:", data.shape)
    print("\nEvents after:")
    print(data["event"].value_counts())
    return data


def load_data(use_cache: bool = True) -> pd.DataFrame:
    """Return the combined, filtered event table.

    If a cached parquet exists and ``use_cache`` is True it is loaded directly;
    otherwise the raw CSVs are combined, filtered, and the result is cached.
    """
    if use_cache and config.COMBINED_PBP_PATH.exists():
        print(f"Loading cached combined data: {config.COMBINED_PBP_PATH}")
        return pd.read_parquet(config.COMBINED_PBP_PATH)

    data = combine_raw_csvs()
    data = filter_events(data)

    try:
        data.to_parquet(config.COMBINED_PBP_PATH, index=False)
        print(f"\nCached combined data to {config.COMBINED_PBP_PATH}")
    except Exception as exc:  # noqa: BLE001 - parquet engine may be missing
        print(f"\n(Could not cache to parquet: {exc}; continuing without cache.)")

    return data


if __name__ == "__main__":
    load_data(use_cache=False)
