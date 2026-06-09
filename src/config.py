"""
Project-wide configuration and constants.

All paths are resolved relative to the repository root so the project runs
identically on any machine after a `git clone` — no Google Drive, no Colab,
no hard-coded user directories.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# config.py lives in <repo>/src, so the repo root is one level up.
REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # one pbp_<season>.csv per season
FIGURES_DIR = REPO_ROOT / "figures"

# Derived/aggregated data products
COMBINED_PBP_PATH = DATA_DIR / "combined_pbp.parquet"
TRAINING_VECTORS_PATH = DATA_DIR / "training_vectors.csv"

# Make sure the directories exist on import.
for _d in (RAW_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# NHL Stats API
# ---------------------------------------------------------------------------
NHL_API = "https://api-web.nhle.com/v1"

# Seasons to pull. A "season" is keyed by its starting year, e.g. 2019 covers
# the 2019-2020 NHL season (regular season + playoffs).
SEASONS = [2019, 2020, 2021, 2022, 2023]

# ---------------------------------------------------------------------------
# Recency-weighting parameters
# ---------------------------------------------------------------------------
# HALFLIFE_GAMES: a game this many starts ago is weighted half as much as the
#   most recent prior game under the exponential-decay scheme.
# ROLLING_WINDOW: window size (in games) for the simple rolling-mean features.
# MIN_GAMES_FOR_ROLLING: a goalie/team needs at least this many prior games
#   before rolling features are computed (otherwise the value is left NaN).
HALFLIFE_GAMES = 30
ROLLING_WINDOW = 10
MIN_GAMES_FOR_ROLLING = 4

# ---------------------------------------------------------------------------
# Feature-engineering vocabulary
# ---------------------------------------------------------------------------
# Every shot type present in the play-by-play data.
SHOT_TYPES = [
    "wrist",
    "snap",
    "slap",
    "tip-in",
    "backhand",
    "deflected",
    "wrap-around",
    "poke",
    "bat",
    "between-legs",
    "cradle",
]

# Column-safe label for each shot type (hyphens/spaces -> underscores).
SHOT_TYPE_LABELS = {s: s.replace("-", "_").replace(" ", "_") for s in SHOT_TYPES}

# Twelve 5-minute buckets spanning the 60 minutes of regulation, in seconds.
TIME_BUCKETS = [(i * 300, (i + 1) * 300) for i in range(12)]

# High-danger shot definition in standard NHL rink coordinates:
# slot area directly in front of the net.
HIGH_DANGER_X_MIN = 70   # |x| greater than this
HIGH_DANGER_Y_MAX = 20   # |y| less than this

# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
# Chronological split: earliest 80% of games (by date) train, latest 20% test.
TEST_FRACTION = 0.20
RANDOM_STATE = 42

# Columns that identify a row but should never be fed to a model as features.
ID_COLUMNS = [
    "game_id",
    "game_date",
    "season",
    "season_year",
    "game_type",
    "goalie_id",
    "goalie_team",
    "opposing_team",
    "opp_game_number",
    "game_number",
]

TARGET_COLUMN = "goals_against"
