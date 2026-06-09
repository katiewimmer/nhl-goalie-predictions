"""
Step 5 - Modeling.

Loads ``data/training_vectors.csv`` and runs the three modeling approaches
described in the report:

* Elastic Net feature selection (158 -> ~31 features).
* Regression of goals allowed (Linear Regression, Random Forest).
* Binned classification of goals allowed (multinomial Logistic Regression).

Train/test split is CHRONOLOGICAL, matching the report: the earliest 80% of
games (ordered by date) train, the most recent 20% test. This prevents
look-ahead bias that a random split would introduce.

The pairwise goalie-comparison model from the original notebook is
intentionally omitted.

Functions return result dictionaries so the visualization scripts and the
results notebook can consume them without re-running the heavy steps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler

from . import config


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def load_training_data(path=config.TRAINING_VECTORS_PATH) -> pd.DataFrame:
    """Load the saved training vectors CSV."""
    df = pd.read_csv(path)
    print(f"Loaded {path}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def prepare_features(training_df: pd.DataFrame) -> pd.DataFrame:
    """Clean the training frame for modeling.

    Drops columns that are >50% missing, removes identifier columns, and
    mean-imputes the remaining missing values. Returns a frame containing only
    feature columns plus the target. ``game_date`` is preserved on the returned
    frame's index order is not relied on; the chronological split is applied
    upstream in ``chronological_split`` using the original frame's date column.
    """
    # Drop sparse columns (>50% NaN)
    cols_to_drop = [c for c in training_df.columns if training_df[c].isna().mean() > 0.5]
    print(f"Dropping {len(cols_to_drop)} sparse columns (>50% NaN).")
    df_clean = training_df.drop(columns=cols_to_drop)

    # Drop identifier columns, keep the target
    feature_cols = [
        c for c in df_clean.columns
        if c not in config.ID_COLUMNS and c != config.TARGET_COLUMN
    ]
    keep = feature_cols + [config.TARGET_COLUMN]
    df_clean = df_clean[keep]

    # Mean-impute remaining missing values
    df_clean = df_clean.fillna(df_clean.mean(numeric_only=True))

    print(f"Prepared feature frame: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns")
    return df_clean


def chronological_split(training_df: pd.DataFrame, prepared_df: pd.DataFrame):
    """Split features/target chronologically (earliest 80% train, latest 20% test).

    ``training_df`` supplies the ``game_date`` ordering; ``prepared_df`` supplies
    the model-ready feature columns. Both must share the same row order, which
    they do because ``build_training_data`` already sorts by date and
    ``prepare_features`` preserves row order.
    """
    order = training_df["game_date"].argsort(kind="stable")
    prepared_sorted = prepared_df.iloc[order].reset_index(drop=True)

    X = prepared_sorted.drop(columns=[config.TARGET_COLUMN])
    y = prepared_sorted[config.TARGET_COLUMN]

    split_idx = int(len(prepared_sorted) * (1 - config.TEST_FRACTION))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Chronological split: {len(X_train):,} train / {len(X_test):,} test")
    return X_train, X_test, y_train, y_test


def within_number(y_true, y_pred, number) -> float:
    """Percentage of predictions within +/- ``number`` of the true value."""
    return float((np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= number).mean() * 100)


# ---------------------------------------------------------------------------
# Elastic Net feature selection
# ---------------------------------------------------------------------------
def select_features_elastic_net(X_train, y_train):
    """Fit ElasticNetCV on scaled features and return the surviving feature names."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    elastic_net = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=config.RANDOM_STATE)
    elastic_net.fit(X_train_scaled, y_train)

    coef = pd.Series(elastic_net.coef_, index=X_train.columns)
    selected = coef[coef != 0].index.tolist()
    print(f"Elastic Net selected {len(selected)} of {X_train.shape[1]} features.")
    return selected, coef


# ---------------------------------------------------------------------------
# Regression models
# ---------------------------------------------------------------------------
def run_linear_regression(X_train, X_test, y_train, y_test, selected_features):
    """Linear Regression on the elastic-net-selected features."""
    model = LinearRegression()
    model.fit(X_train[selected_features], y_train)
    y_pred = model.predict(X_test[selected_features])

    mse = mean_squared_error(y_test, y_pred)
    y_pred_rounded = np.round(y_pred)
    result = {
        "model": model,
        "y_pred": y_pred,
        "y_pred_rounded": y_pred_rounded,
        "mse": mse,
        "exact_pct": within_number(y_test, y_pred_rounded, 0),
        "within_one_pct": within_number(y_test, y_pred_rounded, 1),
    }
    print("\nLinear Regression")
    print(f"  MSE                     : {result['mse']:.2f}")
    print(f"  Exact (rounded)         : {result['exact_pct']:.2f}%")
    print(f"  Within +/- 1 goal       : {result['within_one_pct']:.2f}%")
    return result


def run_random_forest(X_train, X_test, y_train, y_test):
    """Random Forest regression on the full feature set."""
    rf = RandomForestRegressor(n_estimators=100, random_state=config.RANDOM_STATE)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    y_pred_rounded = np.round(y_pred)
    result = {
        "model": rf,
        "y_pred": y_pred,
        "y_pred_rounded": y_pred_rounded,
        "mse": mse,
        "r2": r2,
        "within_one_pct": within_number(y_test, y_pred_rounded, 1),
        "feature_importance": pd.Series(
            rf.feature_importances_, index=X_train.columns
        ).sort_values(ascending=False),
    }
    print("\nRandom Forest Regression")
    print(f"  MSE                     : {result['mse']:.2f}")
    print(f"  R-squared               : {result['r2']:.2f}")
    print(f"  Within +/- 1 goal       : {result['within_one_pct']:.2f}%")
    return result


# ---------------------------------------------------------------------------
# Binned classification
# ---------------------------------------------------------------------------
GOAL_BINS = [-1, 0, 1, 2, 3, 4, float("inf")]
GOAL_BIN_LABELS = [0, 1, 2, 3, 4, 5]


def run_binned_logistic(X_train, X_test, y_train, y_test, selected_features):
    """Multinomial logistic regression over six goals-allowed bins."""
    y_train_bin = pd.cut(y_train, bins=GOAL_BINS, labels=GOAL_BIN_LABELS)
    y_test_bin = pd.cut(y_test, bins=GOAL_BINS, labels=GOAL_BIN_LABELS)

    log_reg = LogisticRegression(max_iter=2000)
    log_reg.fit(X_train[selected_features], y_train_bin)
    y_pred_bin = log_reg.predict(X_test[selected_features])

    accuracy = accuracy_score(y_test_bin, y_pred_bin)
    cm = confusion_matrix(y_test_bin, y_pred_bin, labels=GOAL_BIN_LABELS)
    within_one = within_number(y_test_bin.astype(int), y_pred_bin.astype(int), 1)

    result = {
        "model": log_reg,
        "y_test_bin": y_test_bin,
        "y_pred_bin": y_pred_bin,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "within_one_bin_pct": within_one,
        "labels": GOAL_BIN_LABELS,
    }
    print("\nMultinomial Logistic Regression (6 bins)")
    print(f"  Multiclass accuracy     : {accuracy * 100:.2f}%")
    print(f"  Within +/- 1 bin        : {within_one:.2f}%")
    return result


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all_models(training_df: pd.DataFrame | None = None) -> dict:
    """Run the full modeling pipeline and return all results in one dict."""
    if training_df is None:
        training_df = load_training_data()

    prepared = prepare_features(training_df)
    X_train, X_test, y_train, y_test = chronological_split(training_df, prepared)

    selected_features, en_coef = select_features_elastic_net(X_train, y_train)

    lin = run_linear_regression(X_train, X_test, y_train, y_test, selected_features)
    rf = run_random_forest(X_train, X_test, y_train, y_test)
    logit = run_binned_logistic(X_train, X_test, y_train, y_test, selected_features)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "selected_features": selected_features,
        "elastic_net_coef": en_coef,
        "linear_regression": lin,
        "random_forest": rf,
        "binned_logistic": logit,
        "target_mean": float(y_train.mean()),
    }


if __name__ == "__main__":
    run_all_models()
