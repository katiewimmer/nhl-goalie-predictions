"""
Step 3b - Opponent (offensive) feature engineering.

Mirrors the goaltender pipeline, but from the shooting team's perspective. For
each (team, game) it computes the team's offensive output (shooting percentage
overall and split by strength, period, time bucket, and shot type, plus shot
volumes), then summarises each team's pre-game offensive form using only games
that occurred strictly before the current one.

Every output column is prefixed with ``opp_`` so the table joins cleanly onto
the goaltender features (matched on game_id + opposing team) without column
name collisions.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Stage 1 - raw per-game offensive stats
# ---------------------------------------------------------------------------
def build_team_game_stats(data: pd.DataFrame) -> pd.DataFrame:
    """Per-game offensive output for each team (events where it was shooting)."""
    print("  Building game metadata lookup...")
    game_meta = (
        data[
            ["game_id", "game_date", "season", "season_year", "game_type",
             "home_team", "away_team"]
        ]
        .drop_duplicates(subset="game_id")
        .set_index("game_id")
    )

    shot_events = data[
        data["event"].isin(["shot-on-goal", "goal"]) & data["team"].notna()
    ]
    team_game_groups = list(shot_events.groupby(["team", "game_id"]))
    total = len(team_game_groups)
    print(f"  Found {total:,} team-game combinations to process...\n")

    rows = []
    t0 = time.time()

    for idx, ((team, game_id), grp) in enumerate(team_game_groups):
        if idx % 500 == 0 and idx > 0:
            elapsed = time.time() - t0
            rate = idx / elapsed if elapsed > 0 else 0
            remaining = (total - idx) / rate if rate > 0 else 0
            print(
                f"  [Stage 1] {idx:>6,}/{total:,}  ({100 * idx / total:5.1f}%)  "
                f"{elapsed:5.0f}s elapsed  ~{remaining:5.0f}s remaining"
            )

        meta = game_meta.loc[game_id]
        shots = grp
        n_shots = len(shots)
        goals = int((shots["event"] == "goal").sum())

        opposing_team = meta["away_team"] if team == meta["home_team"] else meta["home_team"]

        row = {
            "team": team,
            "opposing_team": opposing_team,
            "game_id": game_id,
            "game_date": meta["game_date"],
            "season": meta["season"],
            "season_year": meta["season_year"],
            "game_type": meta["game_type"],
            "goals_for": goals,
            "shots_for": n_shots,
            "shooting_pct": goals / n_shots,
        }

        # Shooting % by strength
        ev = shots[shots["strength"] == "EV"]
        row["shot_pct_ev"] = (
            (ev["event"] == "goal").sum() / len(ev) if len(ev) > 0 else np.nan
        )
        pp = shots[shots["strength"].str.contains("PP", na=False)]
        row["shot_pct_pp"] = (
            (pp["event"] == "goal").sum() / len(pp) if len(pp) > 0 else np.nan
        )

        # Shooting % by period
        for period in (1, 2, 3):
            s = shots[shots["period"] == period]
            row[f"shot_pct_p{period}"] = (
                (s["event"] == "goal").sum() / len(s) if len(s) > 0 else np.nan
            )

        # Shooting % by 5-minute time bucket
        for (t_start, t_end) in config.TIME_BUCKETS:
            label = f"shot_pct_min{t_start // 60}_{t_end // 60}"
            s = shots[
                (shots["seconds_elapsed"] >= t_start)
                & (shots["seconds_elapsed"] < t_end)
            ]
            row[label] = (
                (s["event"] == "goal").sum() / len(s) if len(s) > 0 else np.nan
            )

        # Shooting % by shot type
        for shot_type, label in config.SHOT_TYPE_LABELS.items():
            s = shots[shots["shot_type"] == shot_type]
            row[f"shot_pct_shot_{label}"] = (
                (s["event"] == "goal").sum() / len(s) if len(s) > 0 else np.nan
            )

        # High-danger shooting % (same definition as the goalie side)
        valid = shots.dropna(subset=["x_coord", "y_coord"])
        hd = valid[
            (valid["x_coord"].abs() > config.HIGH_DANGER_X_MIN)
            & (valid["y_coord"].abs() < config.HIGH_DANGER_Y_MAX)
        ]
        row["shot_pct_high_danger"] = (
            (hd["event"] == "goal").sum() / len(hd) if len(hd) > 0 else np.nan
        )

        # Raw volume counts
        row["shots_for_ev"] = len(ev)
        row["shots_for_pp"] = len(pp)
        row["shots_for_hd"] = len(hd)

        rows.append(row)

    df = (
        pd.DataFrame(rows)
        .sort_values(["team", "game_date"])
        .reset_index(drop=True)
    )
    print(f"\n  [Stage 1] Done in {time.time() - t0:.0f}s")
    print(f"  Raw stats: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    return df


# ---------------------------------------------------------------------------
# Stage 2 - leak-free recency-weighted opponent features
# ---------------------------------------------------------------------------
def build_leak_free_opponent_features(
    raw_stats: pd.DataFrame,
    halflife: int = config.HALFLIFE_GAMES,
    window: int = config.ROLLING_WINDOW,
    min_games: int = config.MIN_GAMES_FOR_ROLLING,
) -> pd.DataFrame:
    """Same recency-weighting logic as the goalie side, prefixed with ``opp_``."""
    pct_cols = [c for c in raw_stats.columns if c.startswith("shot_pct")]
    vol_cols = ["shots_for", "goals_for", "shots_for_ev", "shots_for_pp", "shots_for_hd"]

    n_teams = raw_stats["team"].nunique()
    total_rows = len(raw_stats)
    print(f"  {n_teams} teams, {total_rows:,} total game rows to process...\n")

    all_records = []
    rows_done = 0
    t0 = time.time()

    for t_idx, (team, grp) in enumerate(raw_stats.groupby("team")):
        if t_idx % 5 == 0 and t_idx > 0:
            elapsed = time.time() - t0
            rate = rows_done / elapsed if elapsed > 0 else 0
            remaining = (total_rows - rows_done) / rate if rate > 0 else 0
            print(
                f"  [Stage 2] Team {t_idx:>3}/{n_teams}  "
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
                "opp_team": team,
                "game_id": row["game_id"],
                "game_date": row["game_date"],
                "season": row["season"],
                "season_year": row["season_year"],
                "game_type": row["game_type"],
                "opp_game_number": i + 1,
            }

            # Workload / scheduling
            if n_past == 0:
                feat["opp_days_rest"] = 0
                feat["opp_games_last_7"] = 0
                feat["opp_games_last_14"] = 0
                feat["opp_games_last_30"] = 0
            else:
                last_date = past["game_date"].iloc[-1]
                feat["opp_days_rest"] = (row["game_date"] - last_date).days
                for days in (7, 14, 30):
                    cutoff = row["game_date"] - pd.Timedelta(days=days)
                    feat[f"opp_games_last_{days}"] = int((past["game_date"] >= cutoff).sum())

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

            for col in pct_cols:
                feat[f"opp_ewm_{col}"] = weighted_mean(col)
                feat[f"opp_roll{window}_{col}"] = rolling_mean(col)

            for col in vol_cols:
                feat[f"opp_ewm_{col}"] = weighted_mean(col)
                feat[f"opp_roll{window}_{col}"] = rolling_mean(col)

            feat["opp_roll_shooting_pct_std"] = rolling_std("shooting_pct")
            feat["opp_roll_goals_for_std"] = rolling_std("goals_for")
            feat["opp_roll_goals_for_mean"] = rolling_mean("goals_for")
            feat["opp_ewm_goals_for"] = weighted_mean("goals_for")
            feat["opp_career_shooting_pct"] = career_mean("shooting_pct")
            feat["opp_career_goals_for_mean"] = career_mean("goals_for")

            all_records.append(feat)

        rows_done += n_games

    df = pd.DataFrame(all_records)
    print(f"\n  [Stage 2] Done in {time.time() - t0:.0f}s")
    print(f"  Leak-free table: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    return df


def build_opponent_features(data: pd.DataFrame) -> pd.DataFrame:
    """Run both stages and return the opponent feature table."""
    print("STAGE 1: Extracting raw per-game offensive team stats...")
    team_raw = build_team_game_stats(data)

    print("STAGE 2: Computing leak-free recency-weighted opponent features...")
    opponent_features = build_leak_free_opponent_features(team_raw)

    print("=" * 65)
    print(f"  Opponent feature table : {opponent_features.shape[0]:,} rows x "
          f"{opponent_features.shape[1]} columns")
    print(f"  Teams : {opponent_features['opp_team'].nunique()}")
    print("=" * 65)
    return opponent_features
