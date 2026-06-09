"""
Step 6 - Result visualizations.

Generates a set of PNG figures into ``figures/`` from a trained set of models.
Designed to be run after ``models.run_all_models`` (or directly, which will
train the models first). Figures produced:

    01_target_distribution.png      distribution of goals allowed (the target)
    02_predicted_vs_actual.png      linear-regression predictions vs truth
    03_within_tolerance.png         exact / within-1 accuracy across models
    04_confusion_matrix.png         binned logistic-regression confusion matrix
    05_feature_importance.png       top random-forest feature importances
    06_elastic_net_selection.png    elastic-net coefficient magnitudes

The palette is drawn from the visual language of the sport: rink ice, the blue
and red lines, and crease paint, so the figures read as a coherent set rather
than matplotlib defaults.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np

from . import config, models

# --- Palette: drawn from a hockey rink -------------------------------------
ICE = "#EAF2F8"        # rink ice
RINK_BLUE = "#1B4F8C"  # blue line
RINK_RED = "#C8102E"   # center/goal line red
CREASE = "#3DA5D9"     # crease paint
INK = "#1A1A2E"        # near-black for text/axes
SLATE = "#6B7A8F"      # muted gridlines/labels

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": SLATE,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "text.color": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
    }
)


def _save(fig, name: str):
    path = config.FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def plot_target_distribution(results):
    y = np.concatenate([results["y_train"].values, results["y_test"].values])
    mean = float(y.mean())

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(-0.5, max(y) + 1.5, 1)
    ax.hist(y, bins=bins, color=RINK_BLUE, edgecolor="white", alpha=0.9)
    ax.axvline(mean, color=RINK_RED, linestyle="--", linewidth=2,
               label=f"mean = {mean:.2f} goals")
    ax.set_title("Distribution of goals allowed per goaltender appearance")
    ax.set_xlabel("Goals allowed")
    ax.set_ylabel("Goaltender appearances")
    ax.legend(frameon=False)
    _save(fig, "01_target_distribution.png")


def plot_predicted_vs_actual(results):
    y_test = results["y_test"].values
    y_pred = results["linear_regression"]["y_pred"]

    fig, ax = plt.subplots(figsize=(7, 7))
    jitter = np.random.default_rng(0).normal(0, 0.06, len(y_test))
    ax.scatter(y_test + jitter, y_pred, s=14, color=CREASE, alpha=0.35, edgecolor="none")
    lo, hi = -0.5, max(y_test.max(), y_pred.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], color=RINK_RED, linewidth=2, label="perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    mse = results["linear_regression"]["mse"]
    ax.set_title(f"Linear regression: predicted vs. actual goals\nMSE = {mse:.2f}")
    ax.set_xlabel("Actual goals allowed")
    ax.set_ylabel("Predicted goals allowed")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "02_predicted_vs_actual.png")


def plot_within_tolerance(results):
    lin = results["linear_regression"]
    rf = results["random_forest"]
    logit = results["binned_logistic"]

    labels = ["Linear\nRegression", "Random\nForest", "Logistic\n(binned)"]
    exact = [lin["exact_pct"], np.nan, logit["accuracy"] * 100]
    within = [lin["within_one_pct"], rf["within_one_pct"], logit["within_one_bin_pct"]]

    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, exact, w, color=RINK_BLUE, label="exact match")
    ax.bar(x + w / 2, within, w, color=CREASE, label="within +/- 1")
    ax.axhline(50, color=SLATE, linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 80)
    ax.set_title("How close are the predictions?")
    for xi, (e, wv) in enumerate(zip(exact, within)):
        if not np.isnan(e):
            ax.text(xi - w / 2, e + 1, f"{e:.1f}", ha="center", fontsize=9, color=INK)
        ax.text(xi + w / 2, wv + 1, f"{wv:.1f}", ha="center", fontsize=9, color=INK)
    ax.legend(frameon=False)
    _save(fig, "03_within_tolerance.png")


def plot_confusion_matrix(results):
    cm = results["binned_logistic"]["confusion_matrix"]
    labels = results["binned_logistic"]["labels"]
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    tick_labels = [str(l) if l < 5 else "5+" for l in labels]
    ax.set_xticklabels(tick_labels)
    ax.set_yticklabels(tick_labels)
    ax.set_xlabel("Predicted goals-allowed bin")
    ax.set_ylabel("Actual goals-allowed bin")
    ax.set_title("Binned classification: where predictions land")
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else INK
            ax.text(j, i, int(val), ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalized share")
    _save(fig, "04_confusion_matrix.png")


def plot_feature_importance(results, top_n=15):
    imp = results["random_forest"]["feature_importance"].head(top_n)[::-1]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(imp.index, imp.values, color=RINK_BLUE, edgecolor="white")
    ax.set_title(f"Top {top_n} features by random-forest importance")
    ax.set_xlabel("Importance")
    ax.tick_params(axis="y", labelsize=8)
    _save(fig, "05_feature_importance.png")


def plot_elastic_net_selection(results, top_n=20):
    coef = results["elastic_net_coef"]
    selected = coef[coef != 0].sort_values(key=abs, ascending=False).head(top_n)[::-1]
    colors = [RINK_RED if v < 0 else RINK_BLUE for v in selected.values]

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(selected.index, selected.values, color=colors, edgecolor="white")
    ax.axvline(0, color=SLATE, linewidth=1)
    ax.set_title(
        f"Elastic Net: {(coef != 0).sum()} features survived selection\n"
        f"(top {min(top_n, (coef != 0).sum())} by |coefficient|)"
    )
    ax.set_xlabel("Standardized coefficient  (blue + / red -)")
    ax.tick_params(axis="y", labelsize=8)
    _save(fig, "06_elastic_net_selection.png")


def generate_all_figures(results=None):
    if results is None:
        results = models.run_all_models()
    print("\nGenerating figures...")
    plot_target_distribution(results)
    plot_predicted_vs_actual(results)
    plot_within_tolerance(results)
    plot_confusion_matrix(results)
    plot_feature_importance(results)
    plot_elastic_net_selection(results)
    print(f"\nAll figures written to {config.FIGURES_DIR}")
    return results


if __name__ == "__main__":
    generate_all_figures()
