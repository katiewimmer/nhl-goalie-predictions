"""
Step 3+4 orchestrator - build the full training dataset from raw data.

Runs the complete feature-engineering pipeline end to end:

    raw season CSVs
        -> combined/filtered event table        (data_loader)
        -> goaltender feature table              (goalie_features)
        -> opponent offensive feature table      (opponent_features)
        -> combined training_vectors.csv         (build_training_data)

Run this once after ``data_collection`` has populated ``data/raw/``:

    python -m src.build_features

It is the bridge between data collection and modeling, and is the slow part of
the project (it iterates over millions of events), so the resulting
``training_vectors.csv`` is what you commit / share rather than re-running.
"""

from __future__ import annotations

from . import (
    build_training_data,
    data_loader,
    goalie_features,
    opponent_features,
)


def main() -> None:
    print("Loading combined event data...")
    data = data_loader.load_data(use_cache=True)

    print("\nBuilding goaltender features...")
    g_feats = goalie_features.build_goalie_features(data)

    print("\nBuilding opponent features...")
    o_feats = opponent_features.build_opponent_features(data)

    print("\nCombining into training vectors...")
    build_training_data.build_training_vectors(data, g_feats, o_feats, save=True)

    print("\nDone. training_vectors.csv is ready for modeling.")


if __name__ == "__main__":
    main()
