import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Teams that were renamed mid-history — pool their records together
TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Deccan Chargers": "Deccan Chargers",  # defunct, kept as-is
}


def normalize_team(name):
    return TEAM_ALIASES.get(name, name)


FEATURE_COLS = [
    "team1_form", "team2_form", "form_diff",
    "h2h_team1_winrate",
    "team1_venue_winrate", "team2_venue_winrate", "venue_winrate_diff",
    "team1_season_winrate", "team2_season_winrate", "season_winrate_diff",
    "team1_batting_avg_at_venue", "team2_batting_avg_at_venue",
    "team1_win_streak", "team2_win_streak", "streak_diff",
    "toss_winner_is_team1", "toss_decision_bat", "toss_venue_effect",
]

LIVE_FEATURE_COLS = [
    "over", "runs_scored", "wickets_fallen", "wickets_in_hand",
    "target", "runs_remaining", "balls_remaining",
    "required_run_rate", "current_run_rate", "run_rate_diff",
]


def _safe_mean(series, default=0.5):
    return series.mean() if len(series) > 0 else default


def build_venue_batting_avg(matches, deliveries):
    """Precompute average runs each team scores at each venue."""
    del_merged = deliveries.merge(
        matches[["id", "venue"]], left_on="match_id", right_on="id", how="left"
    )
    agg = (
        del_merged.groupby(["venue", "batting_team", "match_id"])["total_runs"]
        .sum()
        .reset_index()
        .groupby(["venue", "batting_team"])["total_runs"]
        .mean()
        .reset_index()
        .rename(columns={"total_runs": "avg_runs", "batting_team": "team"})
    )
    return agg  # columns: venue, team, avg_runs


def build_match_features(matches_df, deliveries_df):
    """
    Build pre-match feature matrix with historical performance features.
    Strict temporal ordering — only uses data before each match to avoid leakage.
    Returns DataFrame with FEATURE_COLS + metadata columns + 'target'.
    """
    df = matches_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["winner"]).reset_index(drop=True)
    df["city"] = df["city"].fillna("Unknown")

    # Normalize team names so renamed franchises share history
    for col in ["team1", "team2", "toss_winner", "winner"]:
        df[col] = df[col].map(normalize_team).fillna(df[col])

    venue_batting = build_venue_batting_avg(matches_df, deliveries_df)
    venue_batting_lookup = venue_batting.set_index(["venue", "team"])["avg_runs"].to_dict()

    rows = []
    for i in range(len(df)):
        row = df.iloc[i]
        prev = df.iloc[:i]
        t1, t2, venue, season = row["team1"], row["team2"], row["venue"], row["season"]

        # Recent form — last 5 matches for each team
        t1_prev = prev[(prev["team1"] == t1) | (prev["team2"] == t1)].tail(5)
        t1_form = _safe_mean((t1_prev["winner"] == t1).astype(float))

        t2_prev = prev[(prev["team1"] == t2) | (prev["team2"] == t2)].tail(5)
        t2_form = _safe_mean((t2_prev["winner"] == t2).astype(float))

        # Head-to-head
        h2h = prev[
            ((prev["team1"] == t1) & (prev["team2"] == t2))
            | ((prev["team1"] == t2) & (prev["team2"] == t1))
        ]
        h2h_rate = _safe_mean((h2h["winner"] == t1).astype(float))

        # Venue win rates
        t1_v = prev[((prev["team1"] == t1) | (prev["team2"] == t1)) & (prev["venue"] == venue)]
        t1_venue = _safe_mean((t1_v["winner"] == t1).astype(float))

        t2_v = prev[((prev["team1"] == t2) | (prev["team2"] == t2)) & (prev["venue"] == venue)]
        t2_venue = _safe_mean((t2_v["winner"] == t2).astype(float))

        # Season form
        t1_s = prev[(prev["season"] == season) & ((prev["team1"] == t1) | (prev["team2"] == t1))]
        t1_season = _safe_mean((t1_s["winner"] == t1).astype(float))

        t2_s = prev[(prev["season"] == season) & ((prev["team1"] == t2) | (prev["team2"] == t2))]
        t2_season = _safe_mean((t2_s["winner"] == t2).astype(float))

        # Win streak (last 3 matches)
        t1_last3 = prev[(prev["team1"] == t1) | (prev["team2"] == t1)].tail(3)
        t1_streak = (t1_last3["winner"] == t1).sum()

        t2_last3 = prev[(prev["team1"] == t2) | (prev["team2"] == t2)].tail(3)
        t2_streak = (t2_last3["winner"] == t2).sum()

        # Historical toss effect at this venue
        toss_v = prev[prev["venue"] == venue]
        toss_effect = _safe_mean((toss_v["toss_winner"] == toss_v["winner"]).astype(float))

        # Venue batting average from deliveries
        t1_bat_avg = venue_batting_lookup.get((venue, t1), 150.0)
        t2_bat_avg = venue_batting_lookup.get((venue, t2), 150.0)

        # Toss flags
        toss_is_t1 = int(row["toss_winner"] == t1)
        toss_bat = int(row["toss_decision"] == "bat")

        rows.append({
            "match_id": row["id"],
            "date": row["date"],
            "season": season,
            "team1": t1,
            "team2": t2,
            "venue": venue,
            "city": row["city"],
            "team1_form": t1_form,
            "team2_form": t2_form,
            "form_diff": t1_form - t2_form,
            "h2h_team1_winrate": h2h_rate,
            "team1_venue_winrate": t1_venue,
            "team2_venue_winrate": t2_venue,
            "venue_winrate_diff": t1_venue - t2_venue,
            "team1_season_winrate": t1_season,
            "team2_season_winrate": t2_season,
            "season_winrate_diff": t1_season - t2_season,
            "team1_batting_avg_at_venue": t1_bat_avg,
            "team2_batting_avg_at_venue": t2_bat_avg,
            "team1_win_streak": int(t1_streak),
            "team2_win_streak": int(t2_streak),
            "streak_diff": int(t1_streak) - int(t2_streak),
            "toss_winner_is_team1": toss_is_t1,
            "toss_decision_bat": toss_bat,
            "toss_venue_effect": toss_effect,
            "target": int(row["winner"] == t1),
            "winner": row["winner"],
        })

    return pd.DataFrame(rows)


def build_live_model_data(matches_df, deliveries_df):
    """
    Build training data for in-match (2nd innings) win probability.
    Samples game state at the end of every over in the chase.
    """
    valid = matches_df.dropna(subset=["winner"])
    records = []

    for match_id in valid["id"].unique():
        info = valid[valid["id"] == match_id].iloc[0]
        d = deliveries_df[deliveries_df["match_id"] == match_id]

        inn1 = d[d["inning"] == 1]
        inn2 = d[d["inning"] == 2]
        if inn1.empty or inn2.empty:
            continue

        target = inn1["total_runs"].sum() + 1
        batting_team = inn2["batting_team"].iloc[0]
        batting_won = int(info["winner"] == batting_team)

        # Aggregate over-by-over in innings 2
        for over_end in range(1, 21):
            chunk = inn2[inn2["over"] < over_end]  # overs 0-indexed in deliveries
            if chunk.empty:
                continue

            runs = chunk["total_runs"].sum()
            wickets = int(chunk["is_wicket"].sum()) if "is_wicket" in chunk.columns else 0
            wickets = min(wickets, 10)
            balls = len(chunk)
            balls_rem = max(0, 120 - balls)
            runs_rem = max(0, target - runs)
            rr_curr = (runs / (balls / 6)) if balls > 0 else 0
            rr_req = (runs_rem / (balls_rem / 6)) if balls_rem > 0 else 99

            records.append({
                "over": over_end,
                "runs_scored": runs,
                "wickets_fallen": wickets,
                "wickets_in_hand": 10 - wickets,
                "target": target,
                "runs_remaining": runs_rem,
                "balls_remaining": balls_rem,
                "required_run_rate": min(rr_req, 36.0),
                "current_run_rate": rr_curr,
                "run_rate_diff": rr_curr - rr_req,
                "batting_team_won": batting_won,
            })

    return pd.DataFrame(records)
