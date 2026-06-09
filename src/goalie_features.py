"""
Step 3a - Goaltender feature engineering.

Builds the leak-free, recency-weighted goaltender feature table. Two stages:

1. ``build_goalie_game_stats`` - extract each goalie's *actual* outcomes for
   every game they played: save percentage overall and split by strength,
   period, 5-minute time bucket, shot type, and high-danger location.

2. ``build_leak_free_goalie_features`` - for each (goalie, game) row, summarise
   the goalie's form using ONLY games that occurred strictly before it. Every
   save-percentage column produces two summary features:
       ewm_<col>     exponentially weighted mean (smooth long-run form)
       roll10_<col>  simple mean over the last 10 games (sharp recent form)
   plus workload (rest, games in last 7/14/30 days), stability (rolling std),
   and career averages.

The guarantee that features for game N use only games 1..N-1 is what prevents
data leakage and is the methodological core of the project.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Stage 1 - raw per-game goalie outcomes
# ---------------------------------------------------------------------------
def build_goalie_game_stats(data: pd.DataFrame) -> pd.DataFrame:
    """Extract per-game goalie outcomes from raw play-by-play data.

    Produces one row per (goalie, game) holding that game's actual save
    percentages, broken out across every situation, period, time bucket, and
    shot type. A category with zero shots faced is recorded as NaN (not 0/1),
    which would otherwise mislead the recency-weighted averages downstream.
    """
    print("  Building game metadata lookup...")
    game_meta = (
        data[["game_id", "game_date", "season_year", "game_type"]]
        .drop_duplicates(subset="game_id")
        .set_index("game_id")
    )

    goalie_game_groups = list(
        data[data["goalie_id"].notna()].groupby(["goalie_id", "game_id"])
    )
    total = len(goalie_game_groups)
    print(f"  Found {total:,} goalie-game combinations to process...\n")

    rows = []
    t0 = time.time()

    for idx, ((goalie_id, game_id), grp) in enumerate(goalie_game_groups):
        if idx % 500 == 0 and idx > 0:
            elapsed = time.time() - t0
            rate = idx / elapsed if elapsed > 0 else 0
            remaining = (total - idx) / rate if rate > 0 else 0
            print(
                f"  [Stage 1] {idx:>6,}/{total:,}  ({100 * idx / total:5.1f}%)  "
                f"{elapsed:5.0f}s elapsed  ~{remaining:5.0f}s remaining"
            )

        shots = grp[grp["event"].isin(["shot-on-goal", "goal"])]
        if len(shots) == 0:
            continue

        meta = game_meta.loc[game_id]
        ga = int((shots["event"] == "goal").sum())
        n_shots = len(shots)

        row = {
            "goalie_id": goalie_id,
            "game_id": game_id,
            "game_date": meta["game_date"],
            "season_year": meta["season_year"],
            "game_type": meta["game_type"],
            "goals_against": ga,
            "total_shots": n_shots,
            "sv_pct": 1 - ga / n_shots,
        }

        # Save % by strength
        ev = shots[shots["strength"] == "EV"]
        row["sv_pct_ev"] = (
            1 - (ev["event"] == "goal").sum() / len(ev) if len(ev) > 0 else np.nan
        )
        pp = shots[shots["strength"].str.contains("PP", na=False)]
        row["sv_pct_pp"] = (
            1 - (pp["event"] == "goal").sum() / len(pp) if len(pp) > 0 else np.nan
        )

        # Save % by period
        for period in (1, 2, 3):
            s = shots[shots["period"] == period]
            row[f"sv_pct_p{period}"] = (
                1 - (s["event"] == "goal").sum() / len(s) if len(s) > 0 else np.nan
            )

        # Save % by 5-minute time bucket
        for (t_start, t_end) in config.TIME_BUCKETS:
            label = f"sv_pct_min{t_start // 60}_{t_end // 60}"
            s = shots[
                (shots["seconds_elapsed"] >= t_start)
                & (shots["seconds_elapsed"] < t_end)
            ]
            row[label] = (
                1 - (s["event"] == "goal").sum() / len(s) if len(s) > 0 else np.nan
            )

        # Save % by shot type (NaN if the goalie faced none of that type)
        for shot_type, label in config.SHOT_TYPE_LABELS.items():
            s = shots[shots["shot_type"] == shot_type]
            row[f"sv_pct_shot_{label}"] = (
                1 - (s["event"] == "goal").sum() / len(s) if len(s) > 0 else np.nan
            )

        # High-danger save % (slot area directly in front of the net)
        valid = shots.dropna(subset=["x_coord", "y_coord"])
        hd = valid[
            (valid["x_coord"].abs() > config.HIGH_DANGER_X_MIN)
            & (valid["y_coord"].abs() < config.HIGH_DANGER_Y_MAX)
        ]
        row["sv_pct_high_danger"] = (
            1 - (hd["event"] == "goal").sum() / len(hd) if len(hd) > 0 else np.nan
        )

        rows.append(row)

    df = (
        pd.DataFrame(rows)
        .sort_values(["goalie_id", "game_date"])
        .reset_index(drop=True)
    )
    print(f"\n  [Stage 1] Done in {time.time() - t0:.0f}s")
    print(f"  Raw stats: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    return df


# ---------------------------------------------------------------------------
# Stage 2 - leak-free recency-weighted features
# ---------------------------------------------------------------------------
def build_leak_free_goalie_features(
    raw_stats: pd.DataFrame,
    halflife: int = config.HALFLIFE_GAMES,
    window: int = config.ROLLING_WINDOW,
    min_games: int = config.MIN_GAMES_FOR_ROLLING,
) -> pd.DataFrame:
    """Summarise each goalie's pre-game form using only prior games.

    Exponential-decay weight for a game k starts in the past (k=0 is the most
    recent prior game):

        w(k) = exp(-ln(2) / halflife * k)

    So with halflife=30 the game 30 starts ago is weighted half as much as the
    last game, 60 ago a quarter, and so on. For every save-percentage column we
    emit both ``ewm_<col>`` (this weighted mean) and ``roll<window>_<col>``
    (a simple mean over the last ``window`` games).
    """
    sv_cols = [c for c in raw_stats.columns if c.startswith("sv_pct")]
    n_goalies = raw_stats["goalie_id"].nunique()
    total_rows = len(raw_stats)
    print(f"  {n_goalies} goalies, {total_rows:,} total game rows to process...\n")

    all_records = []
    rows_done = 0
    t0 = time.time()

    for g_idx, (goalie_id, grp) in enumerate(raw_stats.groupby("goalie_id")):
        if g_idx % 10 == 0 and g_idx > 0:
            elapsed = time.time() - t0
            rate = rows_done / elapsed if elapsed > 0 else 0
            remaining = (total_rows - rows_done) / rate if rate > 0 else 0
            print(
                f"  [Stage 2] Goalie {g_idx:>4}/{n_goalies}  "
                f"({100 * rows_done / total_rows:5.1f}% of rows)  "
                f"{elapsed:5.0f}s elapsed  ~{remaining:5.0f}s remaining"
            )

        grp = grp.sort_values("game_date").reset_index(drop=True)
        n_games = len(grp)

        for i in range(n_games):
            row = grp.iloc[i]
            past = grp.iloc[:i]  # strictly prior games - no leakage
            n_past = len(past)

            feat = {
                "goalie_id": goalie_id,
                "game_id": row["game_id"],
                "game_date": row["game_date"],
                "season_year": row["season_year"],
                "game_type": row["game_type"],
                "game_number": i + 1,
                # TARGET: goals allowed in this game. Everything else is pre-game.
                "goals_against": row["goals_against"],
            }

            # Workload / rest
            if n_past == 0:
                feat["days_rest"] = 0
                feat["games_last_7"] = 0
                feat["games_last_14"] = 0
                feat["games_last_30"] = 0
            else:
                last_date = past["game_date"].iloc[-1]
                feat["days_rest"] = (row["game_date"] - last_date).days
                for days in (7, 14, 30):
                    cutoff = row["game_date"] - pd.Timedelta(days=days)
                    feat[f"games_last_{days}"] = int((past["game_date"] >= cutoff).sum())

            # Exponential decay weights (k=0 most recent prior game)
            if n_past > 0:
                k = np.arange(n_past - 1, -1, -1)
                weights = np.exp(-np.log(2) / halflife * k)
                weights = weights / weights.sum()
            else:
                weights = np.array([])

            def weighted_mean(col, _past=past, _w=weights, _n=n_past):
                if _n == 0:
                    return np.nan
                vals = _past[col].values.astype(float)
                mask = ~np.isnan(vals)
                if mask.sum() == 0:
                    return np.nan
                w = _w[mask]
                return float(np.dot(w / w.sum(), vals[mask]))

            def rolling_mean(col, _past=past, _n=n_past):
                if _n < min_games:
                    return np.nan
                vals = _past[col].tail(window).dropna()
                return float(vals.mean()) if len(vals) > 0 else np.nan

            def rolling_std(col, _past=past, _n=n_past):
                if _n < min_games:
                    return np.nan
                vals = _past[col].tail(window).dropna()
                return float(vals.std()) if len(vals) > 1 else np.nan

            def career_mean(col, _past=past):
                vals = _past[col].dropna()
                return float(vals.mean()) if len(vals) > 0 else np.nan

            for col in sv_cols:
                feat[f"ewm_{col}"] = weighted_mean(col)
                feat[f"roll{window}_{col}"] = rolling_mean(col)

            # Stability / variance and career features
            feat["roll_sv_pct_std"] = rolling_std("sv_pct")
            feat["roll_ga_std"] = rolling_std("goals_against")
            feat["roll_ga_mean"] = rolling_mean("goals_against")
            feat["ewm_ga"] = weighted_mean("goals_against")
            feat["career_sv_pct"] = career_mean("sv_pct")
            feat["career_ga_mean"] = career_mean("goals_against")

            all_records.append(feat)

        rows_done += n_games

    df = pd.DataFrame(all_records)
    print(f"\n  [Stage 2] Done in {time.time() - t0:.0f}s")
    print(f"  Leak-free table: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    return df


def build_goalie_features(data: pd.DataFrame) -> pd.DataFrame:
    """Run both stages and return the goaltender feature table."""
    print("STAGE 1: Extracting raw per-game goalie outcomes...")
    goalie_raw = build_goalie_game_stats(data)

    print("STAGE 2: Computing leak-free recency-weighted features...")
    goalie_features = build_leak_free_goalie_features(goalie_raw)

    print("=" * 65)
    print(f"  Goalie feature table : {goalie_features.shape[0]:,} rows x "
          f"{goalie_features.shape[1]} columns")
    print(f"  Goalies : {goalie_features['goalie_id'].nunique()}")
    print(f"  Games   : {goalie_features['game_id'].nunique()}")
    print("=" * 65)
    return goalie_features
