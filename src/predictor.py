import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering import normalize_team

MODELS_DIR = Path(__file__).parent.parent / "models"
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


class IPLPredictor:
    """
    Wraps pre-match and live win probability models.
    Call build_lookup() once with the historical feature DataFrame,
    then use predict_winner() and predict_live().
    """

    def __init__(self):
        best = joblib.load(MODELS_DIR / "best_model.pkl")
        self.scaler = joblib.load(MODELS_DIR / "scaler.pkl")
        self.model = best["model"]
        self.scaled = best["scaled"]
        self.live_model = joblib.load(MODELS_DIR / "live_model.pkl")
        self.feat_df = None  # set via build_lookup()

    def build_lookup(self, feat_df):
        """Store historical feature DataFrame for dynamic lookups."""
        self.feat_df = feat_df

    def _lookup(self, team1, team2, venue):
        """Retrieve latest historical stats for the given matchup."""
        df = self.feat_df
        if df is None:
            return {}

        t1_matches = df[(df["team1"] == team1) | (df["team2"] == team1)].tail(5)
        t1_form = (t1_matches["winner"] == team1).mean() if len(t1_matches) else 0.5

        t2_matches = df[(df["team1"] == team2) | (df["team2"] == team2)].tail(5)
        t2_form = (t2_matches["winner"] == team2).mean() if len(t2_matches) else 0.5

        h2h = df[
            ((df["team1"] == team1) & (df["team2"] == team2))
            | ((df["team1"] == team2) & (df["team2"] == team1))
        ]
        h2h_rate = (h2h["winner"] == team1).mean() if len(h2h) else 0.5

        t1_v = df[((df["team1"] == team1) | (df["team2"] == team1)) & (df["venue"] == venue)]
        t1_venue = (t1_v["winner"] == team1).mean() if len(t1_v) else 0.5

        t2_v = df[((df["team1"] == team2) | (df["team2"] == team2)) & (df["venue"] == venue)]
        t2_venue = (t2_v["winner"] == team2).mean() if len(t2_v) else 0.5

        toss_v = df[df["venue"] == venue]
        toss_effect = (toss_v["toss_winner_is_team1"].mean()) if len(toss_v) else 0.5

        t1_bat = df[df["team1"] == team1]["team1_batting_avg_at_venue"].mean() if len(df[df["team1"] == team1]) else 150.0
        t2_bat = df[df["team1"] == team2]["team1_batting_avg_at_venue"].mean() if len(df[df["team1"] == team2]) else 150.0

        # Season winrate — approximate as last-season overall winrate
        t1_s = df[(df["team1"] == team1) | (df["team2"] == team1)].tail(20)
        t1_season = (t1_s["winner"] == team1).mean() if len(t1_s) else 0.5
        t2_s = df[(df["team1"] == team2) | (df["team2"] == team2)].tail(20)
        t2_season = (t2_s["winner"] == team2).mean() if len(t2_s) else 0.5

        # Win streak (last 3)
        t1_last3 = df[(df["team1"] == team1) | (df["team2"] == team1)].tail(3)
        t1_streak = int((t1_last3["winner"] == team1).sum())
        t2_last3 = df[(df["team1"] == team2) | (df["team2"] == team2)].tail(3)
        t2_streak = int((t2_last3["winner"] == team2).sum())

        return {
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
            "team1_batting_avg_at_venue": t1_bat,
            "team2_batting_avg_at_venue": t2_bat,
            "team1_win_streak": t1_streak,
            "team2_win_streak": t2_streak,
            "streak_diff": t1_streak - t2_streak,
            "toss_venue_effect": toss_effect,
        }

    def predict_winner(self, team1, team2, venue, toss_winner, toss_decision):
        """
        Predict match winner before the game starts.
        Returns dict with 'winner', 'team1_prob', 'team2_prob', 'features'.
        """
        team1, team2 = normalize_team(team1), normalize_team(team2)
        toss_winner = normalize_team(toss_winner)
        stats = self._lookup(team1, team2, venue)
        toss_is_t1 = int(toss_winner == team1)
        toss_bat = int(toss_decision == "bat")

        feat_vec = {
            **stats,
            "toss_winner_is_team1": toss_is_t1,
            "toss_decision_bat": toss_bat,
        }
        X = np.array([[feat_vec[c] for c in FEATURE_COLS]])

        if self.scaled:
            X = self.scaler.transform(X)

        proba = self.model.predict_proba(X)[0]
        team1_prob, team2_prob = proba[1], proba[0]
        winner = team1 if team1_prob >= 0.5 else team2

        return {
            "winner": winner,
            "team1_prob": float(team1_prob),
            "team2_prob": float(team2_prob),
            "features": feat_vec,
        }

    def predict_live(self, over, runs_scored, wickets_fallen, target):
        """
        Predict win probability for the chasing team mid-innings.
        Returns float — probability that the chasing team wins.
        """
        balls_bowled = over * 6
        balls_rem = max(0, 120 - balls_bowled)
        runs_rem = max(0, target - runs_scored)
        rr_curr = runs_scored / over if over > 0 else 0
        rr_req = (runs_rem / (balls_rem / 6)) if balls_rem > 0 else 99

        X = np.array([[
            over, runs_scored, wickets_fallen, 10 - wickets_fallen,
            target, runs_rem, balls_rem,
            min(rr_req, 36.0), rr_curr, rr_curr - min(rr_req, 36.0),
        ]])
        return float(self.live_model.predict_proba(X)[0][1])

    def simulate_chase(self, target, runs_per_over, wickets_per_over):
        """
        Simulate win probability over 20 overs given assumed scoring rates.
        Returns list of (over, win_prob) tuples.
        """
        curve = []
        runs, wickets = 0, 0
        for ov in range(1, 21):
            runs = min(runs + runs_per_over, target + 10)
            wickets = min(wickets + wickets_per_over, 10)
            prob = self.predict_live(ov, runs, int(wickets), target)
            curve.append((ov, prob))
            if runs >= target or wickets >= 10:
                for remaining in range(ov + 1, 21):
                    curve.append((remaining, prob))
                break
        return curve
