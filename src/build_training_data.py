"""
Step 4 - Build the combined training vector.

Joins each goaltender feature row to the pre-game offensive profile of the
team they faced, producing one training row per (game, goalie) with the goals
allowed as the target. Steps:

1. Build a goalie -> opposing-team lookup and flag home/away.
2. Attach the opposing team to the goaltender feature table.
3. Join the opponent offensive features on (game_id, opposing_team).
4. Order columns (ids | goalie features | opponent features | target) and
   write ``data/training_vectors.csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def build_training_vectors(
    data: pd.DataFrame,
    goalie_features: pd.DataFrame,
    opponent_features: pd.DataFrame,
    save: bool = True,
) -> pd.DataFrame:
    """Combine goalie + opponent feature tables into the model-ready dataset."""

    # --- Step 1: goalie -> opposing team lookup -----------------------------
    print("STEP 1: Building goalie -> opposing team lookup...")
    goalie_team = (
        data[data["goalie_id"].notna()][["game_id", "goalie_id", "team"]]
        .drop_duplicates()
        .rename(columns={"team": "goalie_team"})
    )
    game_teams = data[["game_id", "home_team", "away_team"]].drop_duplicates()

    goalie_team = goalie_team.merge(game_teams, on="game_id", how="left")
    goalie_team["opposing_team"] = np.where(
        goalie_team["goalie_team"] == goalie_team["home_team"],
        goalie_team["away_team"],
        goalie_team["home_team"],
    )
    goalie_team["is_home"] = (
        goalie_team["goalie_team"] == goalie_team["home_team"]
    ).astype(int)
    print(f"  Goalie-game matchups found: {len(goalie_team):,}\n")

    # --- Step 2: attach opposing team to goalie features --------------------
    print("STEP 2: Attaching opposing team to goalie_features...")
    goalie_with_opp = goalie_features.merge(
        goalie_team[["game_id", "goalie_id", "goalie_team", "opposing_team", "is_home"]],
        on=["game_id", "goalie_id"],
        how="left",
    )
    n_missing = goalie_with_opp["opposing_team"].isna().sum()
    if n_missing > 0:
        print(f"  WARNING: {n_missing} rows could not be matched to an opponent; dropping.\n")
        goalie_with_opp = goalie_with_opp.dropna(subset=["opposing_team"])
    print(f"  Rows after join: {len(goalie_with_opp):,}\n")

    # --- Step 3: join opponent offensive features ---------------------------
    print("STEP 3: Joining opponent offensive features...")
    opp_cols_to_drop = ["game_date", "season", "season_year", "game_type"]
    opp_slim = opponent_features.drop(
        columns=[c for c in opp_cols_to_drop if c in opponent_features.columns]
    )
    training_df = goalie_with_opp.merge(
        opp_slim,
        left_on=["game_id", "opposing_team"],
        right_on=["game_id", "opp_team"],
        how="left",
    )
    n_missing_feat = training_df["opp_team"].isna().sum()
    if n_missing_feat > 0:
        print(
            f"  NOTE: {n_missing_feat} rows have no opponent features "
            f"(team's first game of the dataset). Kept with NaN opponent cols.\n"
        )
    print(f"  Rows after join: {len(training_df):,}  Columns: {training_df.shape[1]}\n")

    # --- Step 4: cleanup and column ordering --------------------------------
    print("STEP 4: Final cleanup and column ordering...")
    if "opp_team" in training_df.columns:
        training_df = training_df.drop(columns=["opp_team"])

    id_cols = [
        "game_id", "game_date", "season", "season_year", "game_type",
        "goalie_id", "goalie_team", "opposing_team", "is_home", "game_number",
    ]
    id_cols = [c for c in id_cols if c in training_df.columns]
    target_col = [config.TARGET_COLUMN]

    feature_cols = [c for c in training_df.columns if c not in id_cols + target_col]
    goalie_feat_cols = [c for c in feature_cols if not c.startswith("opp_")]
    opp_feat_cols = [c for c in feature_cols if c.startswith("opp_")]

    final_col_order = id_cols + goalie_feat_cols + opp_feat_cols + target_col
    training_df = training_df[final_col_order]
    training_df = training_df.sort_values(
        ["game_date", "game_id", "goalie_id"]
    ).reset_index(drop=True)

    print(
        f"  Column order: {len(id_cols)} ids | {len(goalie_feat_cols)} goalie | "
        f"{len(opp_feat_cols)} opponent | 1 target"
    )

    print("\n" + "=" * 65)
    print("  TRAINING VECTOR COMPLETE")
    print(f"  Shape       : {training_df.shape[0]:,} rows x {training_df.shape[1]} columns")
    print(f"  Goalies     : {training_df['goalie_id'].nunique()}")
    print(f"  Games       : {training_df['game_id'].nunique()}")
    print(f"  Target mean : {training_df[config.TARGET_COLUMN].mean():.3f} goals/game")
    print(f"  Target std  : {training_df[config.TARGET_COLUMN].std():.3f}")
    print("=" * 65)

    if save:
        training_df.to_csv(config.TRAINING_VECTORS_PATH, index=False)
        print(f"\n  Saved to {config.TRAINING_VECTORS_PATH}")

    return training_df
