"""
Step 1 - Data collection.

Pulls play-by-play (PBP) data from the public NHL Stats API
(api-web.nhle.com/v1) for the seasons listed in ``config.SEASONS`` and writes
one CSV per season to ``data/raw/pbp_<season>.csv``.

Each season is cached: if ``pbp_<season>.csv`` already exists it is skipped,
so re-running the script is cheap and resumable. Pulling all five seasons
hits the API thousands of times and takes a while, so the cache matters.

Usage
-----
    python -m src.data_collection                  # pull every season in config
    python -m src.data_collection --seasons 2022   # pull a single season
    python -m src.data_collection --max-games 20    # quick smoke test

This module replaces the original Colab cells that mounted Google Drive and
relied on the ``nhl-api-py`` package. Here we talk to the REST API directly
with ``requests`` so there are no extra dependencies beyond pandas/requests.
"""

from __future__ import annotations

import argparse
import os
import time

import pandas as pd
import requests

from . import config


# ---------------------------------------------------------------------------
# Schedule -> game IDs
# ---------------------------------------------------------------------------
def get_game_ids_for_season(season_year: int) -> pd.DataFrame:
    """Pull every regular-season and playoff game ID for one season.

    Walks the schedule endpoint a week at a time from October 1 of
    ``season_year`` through June 30 of the following year.

    Returns a DataFrame with columns:
        game_id, game_date, home_team, away_team,
        home_team_id, away_team_id, game_type, season
    """
    game_rows = []
    current = pd.Timestamp(f"{season_year}-10-01")
    end = pd.Timestamp(f"{season_year + 1}-06-30")

    while current <= end:
        date_str = current.strftime("%Y-%m-%d")
        try:
            resp = requests.get(f"{config.NHL_API}/schedule/{date_str}", timeout=10)
            if resp.status_code == 200:
                for day in resp.json().get("gameWeek", []):
                    for game in day.get("games", []):
                        # gameType 2 = regular season, 3 = playoffs
                        if game.get("gameType") in (2, 3):
                            game_rows.append(
                                {
                                    "game_id": game["id"],
                                    "game_date": day["date"],
                                    "home_team": game["homeTeam"]["abbrev"],
                                    "away_team": game["awayTeam"]["abbrev"],
                                    # Numeric IDs let us map eventOwnerTeamId
                                    # (numeric) back to an abbreviation later.
                                    "home_team_id": game["homeTeam"]["id"],
                                    "away_team_id": game["awayTeam"]["id"],
                                    "game_type": game["gameType"],
                                    "season": season_year,
                                }
                            )
        except Exception as exc:  # noqa: BLE001 - network hiccups are expected
            print(f"  Warning on {date_str}: {exc}")

        current += pd.Timedelta(weeks=1)  # schedule endpoint returns a week at a time
        time.sleep(0.2)

    df = (
        pd.DataFrame(game_rows)
        .drop_duplicates(subset="game_id")
        .reset_index(drop=True)
    )
    print(f"  Found {len(df)} games for {season_year}")
    return df


# ---------------------------------------------------------------------------
# Situation code -> strength label
# ---------------------------------------------------------------------------
def parse_situation_code(code: str) -> str:
    """Convert a 4-digit NHL situation code into a strength label.

    Format AGBH:
        A = away goalie on ice (1 = yes, 0 = pulled)
        G = away skaters on ice (3-6)
        B = home skaters on ice (3-6)
        H = home goalie on ice (1 = yes, 0 = pulled)

    Example: "1551" -> away goalie in net, 5 away skaters, 5 home skaters,
    home goalie in net -> even strength (EV).
    """
    if not code or len(code) < 4:
        return "EV"

    away_skaters = int(code[1])
    home_skaters = int(code[2])

    if away_skaters == home_skaters:
        return "EV"
    if away_skaters > home_skaters:
        return "PP_away"  # away team on the power play
    return "PP_home"  # home team on the power play


# ---------------------------------------------------------------------------
# Raw PBP JSON -> flat rows
# ---------------------------------------------------------------------------
def fetch_play_by_play(game_id: int) -> dict:
    """Fetch the raw play-by-play JSON for a single game from the REST API."""
    resp = requests.get(f"{config.NHL_API}/gamecenter/{game_id}/play-by-play", timeout=15)
    resp.raise_for_status()
    return resp.json()


def flatten_pbp_to_rows(pbp_raw: dict, game_meta: dict) -> list[dict]:
    """Flatten one game's raw PBP JSON into a list of per-event dicts.

    Normalises the nested NHL schema into the flat column set used by every
    downstream step. Key fields:
        typeDescKey            -> event
        details.goalieInNetId  -> goalie being shot at
        details.eventOwnerTeamId (numeric) -> mapped to team abbreviation
        details.shootingPlayerId / scoringPlayerId -> shooter / scorer
        situationCode          -> 4-digit strength code
    """
    rows = []
    plays = pbp_raw.get("plays", [])
    home_id = pbp_raw.get("homeTeam", {}).get("id")
    away_id = pbp_raw.get("awayTeam", {}).get("id")
    home_abbr = game_meta["home_team"]
    away_abbr = game_meta["away_team"]

    for play in plays:
        details = play.get("details") or {}
        period = play.get("periodDescriptor", {}).get("number", 1)

        # Convert "MM:SS" within a period into total seconds elapsed in the
        # game. Periods are 20 minutes (1200 s) each.
        time_str = play.get("timeInPeriod", "0:00")
        try:
            mins, secs = map(int, time_str.split(":"))
            total_secs = (period - 1) * 1200 + mins * 60 + secs
        except (ValueError, AttributeError):
            total_secs = 0

        # Map the numeric eventOwnerTeamId to a team abbreviation.
        owner_id = details.get("eventOwnerTeamId")
        if owner_id == home_id:
            team_abbr = home_abbr
        elif owner_id == away_id:
            team_abbr = away_abbr
        else:
            team_abbr = None  # faceoffs etc. have no owning team

        strength = parse_situation_code(play.get("situationCode", "1551"))

        rows.append(
            {
                "game_id": game_meta["game_id"],
                "game_date": game_meta["game_date"],
                "season": game_meta["season"],
                "home_team": home_abbr,
                "away_team": away_abbr,
                "period": period,
                "seconds_elapsed": total_secs,
                "event": play.get("typeDescKey", ""),
                "team": team_abbr,
                "strength": strength,
                # Goalie in net is present on shot-on-goal AND goal events.
                "goalie_id": details.get("goalieInNetId"),
                "shooter_id": details.get("shootingPlayerId"),
                "scoring_player_id": details.get("scoringPlayerId"),
                "shot_type": details.get("shotType", ""),
                "x_coord": details.get("xCoord"),
                "y_coord": details.get("yCoord"),
                "zone": details.get("zoneCode", ""),
                "home_score": play.get("homeScore", details.get("homeScore", 0)),
                "away_score": play.get("awayScore", details.get("awayScore", 0)),
                "game_type": game_meta["game_type"],
            }
        )

    return rows


# ---------------------------------------------------------------------------
# Season loader with retry/backoff
# ---------------------------------------------------------------------------
def load_season_pbp(
    season_year: int,
    max_games: int | None = None,
    max_retries: int = 5,
) -> str:
    """Download and cache one full season of play-by-play data.

    Writes ``data/raw/pbp_<season>.csv`` and returns its path. If the file
    already exists the download is skipped. Each game request is retried with
    exponential backoff (1s, 2s, 4s, 8s) to survive API timeouts without
    losing the rest of the season.
    """
    cache_path = config.RAW_DIR / f"pbp_{season_year}.csv"

    if cache_path.exists():
        print(f"  Already cached: {cache_path} - skipping.")
        return str(cache_path)

    print(f"  Fetching game list for {season_year}...")
    games_df = get_game_ids_for_season(season_year)

    if max_games:
        games_df = games_df.head(max_games)
        print(f"  (Testing mode: limited to {max_games} games)")

    all_rows: list[dict] = []
    skipped = 0

    for i, (_, game) in enumerate(games_df.iterrows()):
        if i % 100 == 0:
            print(f"  Game {i} / {len(games_df)}  ({skipped} skipped)...")

        for attempt in range(max_retries):
            try:
                pbp_raw = fetch_play_by_play(game["game_id"])
                all_rows.extend(flatten_pbp_to_rows(pbp_raw, game))
                time.sleep(0.1)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(
                        f"  Timeout on {game['game_id']} "
                        f"(attempt {attempt + 1}/{max_retries}), retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    print(f"  Giving up on {game['game_id']} after {max_retries} attempts: {exc}")
                    skipped += 1

    df = pd.DataFrame(all_rows)
    df.to_csv(cache_path, index=False)
    print(f"  Season {season_year} done - {len(df):,} events, {skipped} games skipped.")
    print(f"  Saved to: {cache_path}\n")
    return str(cache_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull NHL play-by-play data.")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=config.SEASONS,
        help="Season start years to pull (default: config.SEASONS).",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Limit games per season (smoke test).",
    )
    args = parser.parse_args()

    print("=" * 60)
    print(f"Loading PBP for seasons: {args.seasons}")
    print(f"Output directory: {config.RAW_DIR}")
    print("=" * 60 + "\n")

    for season in args.seasons:
        print(f"--- Season {season}-{season + 1} ---")
        load_season_pbp(season, max_games=args.max_games)

    print("\nAll seasons complete. Files written:")
    for season in args.seasons:
        p = config.RAW_DIR / f"pbp_{season}.csv"
        if p.exists():
            size_mb = os.path.getsize(p) / 1e6
            print(f"  pbp_{season}.csv  ({size_mb:.1f} MB)")
        else:
            print(f"  pbp_{season}.csv  MISSING - check for errors above")


if __name__ == "__main__":
    main()
