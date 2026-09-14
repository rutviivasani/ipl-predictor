import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predictor import IPLPredictor

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IPL Match Predictor Pro",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODELS_DIR = Path(__file__).parent.parent / "models"
DATA_DIR = Path(__file__).parent.parent / "data"

# ── Design tokens (kept in sync with .streamlit/config.toml) ─────────────────
BG = "#0A0E16"
CARD = "#131A2A"
CARD2 = "#161E30"
BORDER = "rgba(255,255,255,0.10)"
BORDER_STRONG = "rgba(255,255,255,0.16)"
GRID = "rgba(255,255,255,0.06)"
TEXT = "#EAEEF6"
TEXT_DIM = "#8B93A7"
TEXT_FAINT = "#5B6478"
TEAL = "#17D9BE"
BLUE = "#2E8BE6"
GOLD = "#F4C430"
DANGER = "#F0596B"
SUCCESS = "#2ED88A"

# ── Global CSS ─────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }

/* Ambient stadium-glow backdrop */
.stApp, [data-testid="stAppViewContainer"] {
  background-color: #0A0E16;
  background-image:
    radial-gradient(circle at 12% -5%, rgba(23,217,190,0.14), transparent 38%),
    radial-gradient(circle at 88% 0%, rgba(46,139,230,0.13), transparent 42%),
    radial-gradient(circle at 50% 115%, rgba(244,196,48,0.06), transparent 45%),
    linear-gradient(rgba(255,255,255,0.02) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.02) 1px, transparent 1px);
  background-size: auto, auto, auto, 42px 42px, 42px 42px;
}

/* Layout */
.main .block-container { max-width: 1320px; padding-top: 1.6rem; padding-bottom: 3rem; }
[data-testid="stToolbar"] { visibility: hidden; height: 0; }
footer { visibility: hidden; }
[data-testid="stDecoration"] { background: linear-gradient(90deg, #17D9BE, #2E8BE6, #F4C430); height: 3px; }

/* Headings */
h1, h2, h3 { font-family: 'Sora', sans-serif !important; font-weight: 700 !important; letter-spacing: -0.01em; }
[data-testid="stCaptionContainer"], .stCaption { color: #5B6478 !important; }

/* Hero */
.hero { text-align: center; padding: 0; display: flex; align-items: center; justify-content: center;
  gap: 0.9rem; flex-wrap: wrap; margin-bottom: 1rem; }
.hero-badge { font-size: 1.9rem; filter: drop-shadow(0 4px 14px rgba(23,217,190,0.35)); }
.hero h1 { font-size: 1.7rem !important; margin: 0 !important; font-weight: 800 !important;
  background: linear-gradient(135deg, #ffffff 15%, #17D9BE 80%);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero h1 span { background: linear-gradient(135deg, #17D9BE, #2E8BE6);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero-sub { color: #8B93A7; font-size: 0.85rem; text-align: left; max-width: 380px; margin: 0; line-height: 1.35; }
.hero-pills { display: none; }
.pill { background: #131A2A; border: 1px solid rgba(255,255,255,0.10); color: #8B93A7;
  padding: 0.38rem 0.9rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.02em; }

/* Tabs -> pill segmented control */
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: #131A2A; padding: 6px; border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.10); width: fit-content; margin: 0 auto 1.3rem auto; }
.stTabs [data-baseweb="tab"] { height: 42px; border-radius: 999px; padding: 0 20px; color: #8B93A7;
  font-weight: 600; font-size: 0.86rem; background: transparent; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #17D9BE, #2E8BE6); color: #06121A !important; }
.stTabs [data-baseweb="tab-highlight"] { display: none; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* Buttons */
div.stButton > button {
  background: linear-gradient(135deg, #17D9BE, #2E8BE6); color: #06121A; border: none;
  border-radius: 12px; font-weight: 700; padding: 0.7rem 1.4rem; letter-spacing: 0.01em;
  box-shadow: 0 8px 24px -8px rgba(23,217,190,0.45); transition: transform 0.15s ease, box-shadow 0.15s ease; }
div.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 12px 28px -8px rgba(23,217,190,0.6); color: #06121A; }
div.stButton > button:active { transform: translateY(0); }

/* Metrics */
div[data-testid="stMetric"] { background: linear-gradient(180deg, #161E30, #131A2A);
  border: 1px solid rgba(255,255,255,0.10); border-radius: 14px; padding: 0.9rem 1rem; }
div[data-testid="stMetricLabel"] { color: #8B93A7 !important; font-size: 0.76rem !important;
  text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600 !important; }
div[data-testid="stMetricValue"] { font-family: 'Sora', sans-serif !important; font-weight: 700 !important; }

/* Plotly chart cards */
div[data-testid="stPlotlyChart"] { background: #131A2A; border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px; padding: 0.7rem 0.7rem 0.2rem; box-shadow: 0 4px 24px -10px rgba(0,0,0,0.55);
  box-sizing: border-box !important; overflow: hidden !important; }
div[data-testid="stPlotlyChart"] > div { box-sizing: border-box !important; }

/* Dataframes */
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,0.10); }

/* Inputs */
.stSelectbox label, .stRadio label, .stSlider label, .stNumberInput label, .stMultiSelect label {
  font-weight: 600 !important; color: #8B93A7 !important; font-size: 0.85rem !important; }
div[data-baseweb="select"] > div { background: #161E30 !important; border-radius: 10px !important; }

/* Alerts */
div[data-testid="stAlert"] { border-radius: 12px; border: 1px solid rgba(255,255,255,0.16); }

/* Dividers */
hr { border-color: rgba(255,255,255,0.10) !important; margin: 2rem 0 !important; }

/* Markdown tables (Model Comparison explainer) */
.stMarkdown table { border-collapse: collapse; width: 100%; }
.stMarkdown table th { background: #161E30; color: #EAEEF6; font-family: 'Sora', sans-serif;
  font-weight: 600; padding: 0.55rem 0.8rem; border-bottom: 1px solid rgba(255,255,255,0.16); }
.stMarkdown table td { padding: 0.5rem 0.8rem; border-bottom: 1px solid rgba(255,255,255,0.08); color: #8B93A7; }

/* Winner reveal card */
.winner-card { text-align: center; background: linear-gradient(180deg, rgba(23,217,190,0.12), #131A2A 68%);
  border: 1px solid rgba(255,255,255,0.16); border-radius: 16px; padding: 1.5rem 1rem 1.2rem; margin-bottom: 0.9rem; }
.winner-label { color: #8B93A7; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.09em;
  font-weight: 700; margin-bottom: 0.35rem; }
.winner-name { font-family: 'Sora', sans-serif; font-weight: 800; font-size: 1.65rem; color: #EAEEF6; }

/* Team badges */
.team-badge { border-radius: 50%; display: flex; align-items: center; justify-content: center;
  background: radial-gradient(circle at 30% 25%, color-mix(in srgb, var(--tc) 82%, white 18%), var(--tc) 62%);
  color: #ffffff; font-family: 'Sora', sans-serif; font-weight: 800; letter-spacing: -0.02em;
  box-shadow: 0 0 0 3px rgba(255,255,255,0.08), 0 10px 26px -8px color-mix(in srgb, var(--tc) 70%, transparent);
  text-shadow: 0 1px 3px rgba(0,0,0,0.4); flex-shrink: 0; }

/* Matchup banner (Predictor tab) */
.matchup-banner { display: flex; align-items: center; justify-content: center; gap: 2.2rem;
  background: radial-gradient(ellipse at 50% 0%, rgba(23,217,190,0.10), transparent 70%), #131A2A;
  border: 1px solid rgba(255,255,255,0.10); border-radius: 18px; padding: 1.5rem 1rem;
  margin: 0.3rem 0 1.3rem; }
.matchup-team { display: flex; flex-direction: column; align-items: center; gap: 0.55rem; }
.matchup-team-name { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 0.86rem;
  color: #EAEEF6; text-align: center; max-width: 150px; }
.matchup-vs { font-family: 'Sora', sans-serif; font-weight: 800; font-size: 1.4rem;
  color: #5B6478; letter-spacing: 0.06em; }

/* Footer */
.app-footer { margin-top: 2.6rem; text-align: center; }
.app-footer-line { height: 1px; background: rgba(255,255,255,0.10); margin-bottom: 1.3rem; }
.footer-chips { display: flex; gap: 0.4rem; justify-content: center; flex-wrap: wrap; margin-bottom: 0.7rem; }
.footer-chips span { background: #131A2A; border: 1px solid rgba(255,255,255,0.10); color: #8B93A7;
  padding: 0.3rem 0.7rem; border-radius: 8px; font-size: 0.72rem; font-weight: 600; }
.footer-text { color: #5B6478; font-size: 0.76rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ── Load cached artifacts ─────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data...")
def load_data():
    matches = pd.read_csv(DATA_DIR / "matches.csv")
    deliveries = pd.read_csv(DATA_DIR / "deliveries.csv.zip")
    matches["date"] = pd.to_datetime(matches["date"])
    return matches, deliveries


@st.cache_data(show_spinner="Loading features...")
def load_features():
    return joblib.load(MODELS_DIR / "feat_df.pkl")


@st.cache_data(show_spinner="Loading live data...")
def load_live():
    return joblib.load(MODELS_DIR / "live_df.pkl")


@st.cache_resource(show_spinner="Loading models...")
def load_predictor(feat_df):
    p = IPLPredictor()
    p.build_lookup(feat_df)
    return p


@st.cache_data(show_spinner="Loading model results...")
def load_model_results():
    return joblib.load(MODELS_DIR / "all_models.pkl")


TEAM_COLORS = {
    "Mumbai Indians": "#004BA0",
    "Chennai Super Kings": "#FDB913",
    "Royal Challengers Bangalore": "#EC1C24",
    "Kolkata Knight Riders": "#3A225D",
    "Delhi Capitals": "#0078BC",
    "Delhi Daredevils": "#0078BC",
    "Rajasthan Royals": "#E8218C",
    "Punjab Kings": "#ED1B24",
    "Kings XI Punjab": "#ED1B24",
    "Sunrisers Hyderabad": "#FF6600",
    "Gujarat Titans": "#1C4E9D",
    "Lucknow Super Giants": "#A72056",
    "Deccan Chargers": "#F5A623",
    "Kochi Tuskers Kerala": "#0055A5",
    "Rising Pune Supergiant": "#9B2335",
    "Rising Pune Supergiants": "#9B2335",
    "Pune Warriors": "#004E98",
    "Gujarat Lions": "#FF5900",
}

TEAM_ABBR = {
    "Mumbai Indians": "MI",
    "Chennai Super Kings": "CSK",
    "Royal Challengers Bangalore": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Delhi Capitals": "DC",
    "Delhi Daredevils": "DD",
    "Rajasthan Royals": "RR",
    "Punjab Kings": "PBKS",
    "Kings XI Punjab": "KXIP",
    "Sunrisers Hyderabad": "SRH",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Deccan Chargers": "DCH",
    "Kochi Tuskers Kerala": "KTK",
    "Rising Pune Supergiant": "RPS",
    "Rising Pune Supergiants": "RPS",
    "Pune Warriors": "PWI",
    "Gujarat Lions": "GL",
}


def team_abbr(name):
    if name in TEAM_ABBR:
        return TEAM_ABBR[name]
    words = [w for w in name.split() if w[:1].isupper()]
    return ("".join(w[0] for w in words[:4]) or name[:3]).upper()


def team_badge(name, size=64):
    """Original crest-style badge: team-brand-color gradient + initials. No third-party logos."""
    color = TEAM_COLORS.get(name, TEAL)
    abbr = team_abbr(name)
    font_size = round(size * 0.34)
    return (
        f'<div class="team-badge" style="--tc:{color}; width:{size}px; height:{size}px; '
        f'font-size:{font_size}px;">{abbr}</div>'
    )


FEATURE_LABELS = {
    "team1_form": "Recent Form (T1)",
    "team2_form": "Recent Form (T2)",
    "form_diff": "Form Difference",
    "h2h_team1_winrate": "H2H Win Rate (T1)",
    "team1_venue_winrate": "Venue Win Rate (T1)",
    "team2_venue_winrate": "Venue Win Rate (T2)",
    "venue_winrate_diff": "Venue Win Rate Diff",
    "team1_season_winrate": "Season Win Rate (T1)",
    "team2_season_winrate": "Season Win Rate (T2)",
    "season_winrate_diff": "Season Win Rate Diff",
    "team1_batting_avg_at_venue": "Batting Avg Venue (T1)",
    "team2_batting_avg_at_venue": "Batting Avg Venue (T2)",
    "team1_win_streak": "Win Streak (T1, last 3)",
    "team2_win_streak": "Win Streak (T2, last 3)",
    "streak_diff": "Streak Difference",
    "toss_winner_is_team1": "Toss Won by T1",
    "toss_decision_bat": "Toss Decision: Bat",
    "toss_venue_effect": "Toss Effect at Venue",
}


# ── Chart theming helper ───────────────────────────────────────────────────────
def theme_chart(fig, height=None, y_categoryorder=None, x_range=None, y_range=None, showlegend=None):
    """Applies one consistent visual theme to every Plotly figure in the app."""
    layout_kwargs = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        title_font=dict(family="Sora, sans-serif", size=15, color=TEXT),
        margin=dict(t=48, b=36, l=10, r=16),
        hoverlabel=dict(bgcolor=CARD2, font_family="Inter, sans-serif", font_color=TEXT, bordercolor=BORDER),
        legend=dict(font=dict(color=TEXT_DIM, size=11)),
    )
    if height:
        layout_kwargs["height"] = height
    if showlegend is not None:
        layout_kwargs["showlegend"] = showlegend
    if y_categoryorder:
        layout_kwargs["yaxis"] = {"categoryorder": y_categoryorder}
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=11))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=11))
    if x_range:
        fig.update_xaxes(range=x_range)
    if y_range:
        fig.update_yaxes(range=y_range)
    return fig


def gauge(prob, title="Win Probability"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={"text": title, "font": {"size": 14, "family": "Inter, sans-serif", "color": TEXT_DIM}},
        number={"suffix": "%", "font": {"size": 32, "family": "Sora, sans-serif", "color": TEXT}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0, "showticklabels": False},
            "bar": {"color": TEAL if prob >= 0.5 else DANGER, "thickness": 0.28},
            "bgcolor": "rgba(255,255,255,0.04)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(240,89,107,0.12)"},
                {"range": [40, 60], "color": "rgba(244,196,48,0.10)"},
                {"range": [60, 100], "color": "rgba(23,217,190,0.12)"},
            ],
            "threshold": {"line": {"color": TEXT_DIM, "width": 2}, "thickness": 0.75, "value": 50},
        },
    ))
    fig.update_layout(
        height=220,
        margin=dict(t=44, b=8, l=24, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT),
    )
    return fig


# ── MAIN ──────────────────────────────────────────────────────────────────────
matches, deliveries = load_data()

try:
    feat_df = load_features()
    live_df = load_live()
    predictor = load_predictor(feat_df)
    model_results = load_model_results()
    models_ready = True
except Exception as e:
    models_ready = False
    load_error = e

# Hero
st.markdown(
    """
    <div class="hero">
      <div class="hero-badge">🏏</div>
      <h1>IPL Match Predictor <span>Pro</span></h1>
      <p class="hero-sub">ML win-probability engine trained on 2008–2024 ball-by-ball IPL data ·
      XGBoost · LightGBM · Optuna</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not models_ready:
    st.error("Models failed to load. See the error details below — likely a package version mismatch.")
    st.exception(load_error)
    st.stop()

tabs = st.tabs(["📊 EDA Explorer", "🎯 Pre-Match Predictor", "📈 Live Win Probability", "🤖 Model Comparison", "🏆 Team Analytics"])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 — EDA Explorer
# ═══════════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("Exploratory Data Analysis")
    valid = matches.dropna(subset=["winner"])

    row1_c1, row1_c2 = st.columns(2)

    with row1_c1:
        wins = valid["winner"].value_counts().head(12).reset_index()
        wins.columns = ["Team", "Wins"]
        fig = px.bar(wins, x="Wins", y="Team", orientation="h",
                     color="Team", color_discrete_map=TEAM_COLORS,
                     title="All-Time Team Wins (Top 12)")
        theme_chart(fig, showlegend=False, y_categoryorder="total ascending")
        st.plotly_chart(fig, use_container_width=True)

    with row1_c2:
        toss = valid.copy()
        toss["toss_helped"] = toss["toss_winner"] == toss["winner"]
        toss_rate = toss.groupby("toss_decision")["toss_helped"].mean().reset_index()
        toss_rate.columns = ["Decision", "Win Rate"]
        toss_rate["Win Rate %"] = toss_rate["Win Rate"] * 100
        fig2 = px.bar(toss_rate, x="Decision", y="Win Rate %", color="Decision",
                      color_discrete_sequence=[BLUE, TEAL],
                      title="Win Rate After Winning Toss (by Decision)")
        theme_chart(fig2, showlegend=False, y_range=[0, 100])
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    row2_c1, row2_c2 = st.columns(2)

    with row2_c1:
        season_wins = valid.groupby(["season", "winner"]).size().reset_index(name="wins")
        top_teams = valid["winner"].value_counts().head(8).index.tolist()
        season_wins = season_wins[season_wins["winner"].isin(top_teams)]
        fig3 = px.line(season_wins, x="season", y="wins", color="winner",
                       color_discrete_map=TEAM_COLORS,
                       title="Season-Wise Wins (Top 8 Teams)",
                       markers=True)
        theme_chart(fig3)
        fig3.update_layout(xaxis_tickangle=-45, legend_title="Team")
        st.plotly_chart(fig3, use_container_width=True)

    with row2_c2:
        venue_wins = valid.groupby("venue")["winner"].count().reset_index()
        venue_wins.columns = ["Venue", "Matches"]
        venue_wins = venue_wins.sort_values("Matches", ascending=False).head(12)
        fig4 = px.bar(venue_wins, x="Matches", y="Venue", orientation="h",
                      color="Matches", color_continuous_scale="Teal",
                      title="Most Matches Hosted (Top 12 Venues)")
        theme_chart(fig4, showlegend=False, y_categoryorder="total ascending")
        st.plotly_chart(fig4, use_container_width=True)

    st.divider()
    st.subheader("Head-to-Head Win Matrix")

    all_teams = sorted(valid["winner"].dropna().unique())
    selected_teams = st.multiselect("Select teams for H2H matrix", all_teams,
                                    default=[t for t in ["Mumbai Indians", "Chennai Super Kings",
                                                          "Royal Challengers Bangalore", "Kolkata Knight Riders",
                                                          "Delhi Capitals", "Rajasthan Royals",
                                                          "Sunrisers Hyderabad", "Punjab Kings"] if t in all_teams])
    if len(selected_teams) >= 2:
        h2h_data = []
        for t1 in selected_teams:
            row_data = {"Team": t1}
            for t2 in selected_teams:
                if t1 == t2:
                    row_data[t2] = None
                    continue
                games = valid[
                    ((valid["team1"] == t1) & (valid["team2"] == t2))
                    | ((valid["team1"] == t2) & (valid["team2"] == t1))
                ]
                wins = (games["winner"] == t1).sum()
                total = len(games)
                row_data[t2] = round(wins / total * 100, 1) if total > 0 else None
            h2h_data.append(row_data)

        h2h_df = pd.DataFrame(h2h_data).set_index("Team")
        fig5 = px.imshow(h2h_df, text_auto=True, color_continuous_scale="RdYlGn",
                         zmin=0, zmax=100, title="Win % (row team beats column team)")
        theme_chart(fig5, height=450)
        st.plotly_chart(fig5, use_container_width=True)

    st.divider()
    st.subheader("Result Margin Distribution")
    rc1, rc2 = st.columns(2)
    with rc1:
        runs_wins = valid[valid["result"] == "runs"].dropna(subset=["result_margin"])
        fig6 = px.histogram(runs_wins, x="result_margin", nbins=30, color_discrete_sequence=[BLUE],
                            title="Win by Runs — Margin Distribution")
        theme_chart(fig6)
        st.plotly_chart(fig6, use_container_width=True)
    with rc2:
        wkt_wins = valid[valid["result"] == "wickets"].dropna(subset=["result_margin"])
        fig7 = px.histogram(wkt_wins, x="result_margin", nbins=10, color_discrete_sequence=[TEAL],
                            title="Win by Wickets — Margin Distribution")
        theme_chart(fig7)
        st.plotly_chart(fig7, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 2 — Pre-Match Predictor
# ═══════════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("Pre-Match Winner Prediction")
    st.caption("Select match details below. The model uses historical form, H2H records, venue stats, and toss data.")

    all_teams_sorted = sorted(matches["team1"].dropna().unique().tolist() + matches["team2"].dropna().unique().tolist())
    all_teams_sorted = sorted(set(all_teams_sorted))
    all_venues = sorted(matches["venue"].dropna().unique())

    pc1, pc2 = st.columns(2)
    with pc1:
        team1 = st.selectbox("Team 1 (batting first / listed first)", all_teams_sorted,
                             index=all_teams_sorted.index("Mumbai Indians") if "Mumbai Indians" in all_teams_sorted else 0)
    with pc2:
        team2_opts = [t for t in all_teams_sorted if t != team1]
        team2 = st.selectbox("Team 2", team2_opts,
                             index=team2_opts.index("Chennai Super Kings") if "Chennai Super Kings" in team2_opts else 0)

    st.markdown(
        f"""
        <div class="matchup-banner">
          <div class="matchup-team">{team_badge(team1, 76)}<div class="matchup-team-name">{team1}</div></div>
          <div class="matchup-vs">VS</div>
          <div class="matchup-team">{team_badge(team2, 76)}<div class="matchup-team-name">{team2}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pc3, pc4, pc5 = st.columns(3)
    with pc3:
        venue = st.selectbox("Venue", all_venues,
                             index=all_venues.index("Wankhede Stadium") if "Wankhede Stadium" in all_venues else 0)
    with pc4:
        toss_winner = st.radio("Toss Won By", [team1, team2], horizontal=True)
    with pc5:
        toss_decision = st.radio("Toss Decision", ["bat", "field"], horizontal=True)

    st.divider()

    if st.button("Predict Winner", type="primary", use_container_width=True):
        result = predictor.predict_winner(team1, team2, venue, toss_winner, toss_decision)
        winner = result["winner"]
        t1p = result["team1_prob"]
        t2p = result["team2_prob"]
        feats = result["features"]

        win_col, details_col = st.columns([1, 2])

        with win_col:
            st.markdown(
                f"""
                <div class="winner-card">
                  <div class="winner-label">Predicted Winner</div>
                  <div style="display:flex; align-items:center; justify-content:center; gap:0.7rem; margin-top:0.3rem;">
                    {team_badge(winner, 44)}
                    <div class="winner-name">🏆 {winner}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(gauge(t1p, f"{team1} Win Probability"), use_container_width=True)
            m1, m2 = st.columns(2)
            m1.metric(team1, f"{t1p*100:.1f}%")
            m2.metric(team2, f"{t2p*100:.1f}%")

        with details_col:
            st.markdown("**Key Factors Behind Prediction**")
            factor_data = {
                "Factor": [
                    "Recent Form (last 5 matches)",
                    "Head-to-Head Record",
                    "Venue Win Rate",
                    "Season Win Rate",
                    "Batting Avg at Venue",
                ],
                team1: [
                    f"{feats['team1_form']*100:.0f}%",
                    f"{feats['h2h_team1_winrate']*100:.0f}%",
                    f"{feats['team1_venue_winrate']*100:.0f}%",
                    f"{feats['team1_season_winrate']*100:.0f}%",
                    f"{feats['team1_batting_avg_at_venue']:.0f}",
                ],
                team2: [
                    f"{feats['team2_form']*100:.0f}%",
                    f"{(1-feats['h2h_team1_winrate'])*100:.0f}%",
                    f"{feats['team2_venue_winrate']*100:.0f}%",
                    f"{feats['team2_season_winrate']*100:.0f}%",
                    f"{feats['team2_batting_avg_at_venue']:.0f}",
                ],
            }
            st.dataframe(pd.DataFrame(factor_data), use_container_width=True, hide_index=True)

            st.markdown(f"**Toss:** {toss_winner} won and chose to **{toss_decision}** · "
                        f"Toss historically decides outcome at this venue **{feats['toss_venue_effect']*100:.0f}%** of the time")

            # Probability bar
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(name=team1, x=[t1p * 100], y=[""], orientation="h",
                                     marker_color=TEAM_COLORS.get(team1, BLUE), text=f"{t1p*100:.1f}%",
                                     textposition="inside"))
            fig_bar.add_trace(go.Bar(name=team2, x=[t2p * 100], y=[""], orientation="h",
                                     marker_color=TEAM_COLORS.get(team2, TEAL), text=f"{t2p*100:.1f}%",
                                     textposition="inside"))
            theme_chart(fig_bar, height=80, showlegend=True)
            fig_bar.update_layout(barmode="stack", margin=dict(t=5, b=5, l=5, r=5))
            fig_bar.update_xaxes(range=[0, 100], visible=False)
            fig_bar.update_yaxes(visible=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        # Feature importance radar
        st.divider()
        st.markdown("**Feature Contribution Snapshot**")
        cats = ["Recent Form", "H2H Record", "Venue Record", "Season Form", "Batting Avg"]
        t1_vals = [feats["team1_form"], feats["h2h_team1_winrate"], feats["team1_venue_winrate"],
                   feats["team1_season_winrate"], min(feats["team1_batting_avg_at_venue"] / 200, 1.0)]
        t2_vals = [feats["team2_form"], 1 - feats["h2h_team1_winrate"], feats["team2_venue_winrate"],
                   feats["team2_season_winrate"], min(feats["team2_batting_avg_at_venue"] / 200, 1.0)]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=t1_vals + [t1_vals[0]], theta=cats + [cats[0]],
                                             fill="toself", name=team1,
                                             line_color=TEAM_COLORS.get(team1, BLUE)))
        fig_radar.add_trace(go.Scatterpolar(r=t2_vals + [t2_vals[0]], theta=cats + [cats[0]],
                                             fill="toself", name=team2,
                                             line_color=TEAM_COLORS.get(team2, TEAL)))
        theme_chart(fig_radar, height=350)
        fig_radar.update_layout(polar=dict(
            bgcolor="rgba(255,255,255,0.03)",
            radialaxis=dict(range=[0, 1], gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=9)),
            angularaxis=dict(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=10)),
        ))
        st.plotly_chart(fig_radar, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 3 — Live Win Probability
# ═══════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("Live In-Match Win Probability")
    st.caption("Enter the current match state during the 2nd innings chase. Probability updates instantly.")

    lc1, lc2, lc3, lc4 = st.columns(4)
    with lc1:
        live_target = st.number_input("Target (1st innings total + 1)", min_value=50, max_value=350, value=180)
    with lc2:
        live_runs = st.number_input("Runs Scored (so far)", min_value=0, max_value=350, value=80)
    with lc3:
        live_wickets = st.number_input("Wickets Fallen", min_value=0, max_value=10, value=2)
    with lc4:
        live_over = st.slider("Overs Completed", min_value=1, max_value=20, value=10)

    live_prob = predictor.predict_live(live_over, live_runs, live_wickets, live_target)

    lv1, lv2, lv3 = st.columns([1, 1, 1])
    balls_rem = max(0, 120 - live_over * 6)
    runs_rem = max(0, live_target - live_runs)
    rrr = runs_rem / (balls_rem / 6) if balls_rem > 0 else 99

    with lv1:
        st.plotly_chart(gauge(live_prob, "Chasing Team Win Prob"), use_container_width=True)
    with lv2:
        st.metric("Runs Required", runs_rem)
        st.metric("Balls Remaining", balls_rem)
    with lv3:
        st.metric("Required Run Rate", f"{rrr:.2f}")
        curr_rr = live_runs / live_over if live_over > 0 else 0
        st.metric("Current Run Rate", f"{curr_rr:.2f}", delta=f"{curr_rr - rrr:.2f} vs RRR")

    st.divider()
    st.markdown("**Simulate Win Probability Curve**")
    sc1, sc2 = st.columns(2)
    with sc1:
        sim_rpo = st.slider("Assumed Runs Per Over", min_value=4.0, max_value=14.0, value=float(round(rrr, 1)), step=0.5)
    with sc2:
        sim_wpo = st.slider("Wickets Per Over (avg)", min_value=0.0, max_value=1.0, value=0.3, step=0.1)

    curve = predictor.simulate_chase(live_target, sim_rpo, sim_wpo)
    curve_df = pd.DataFrame(curve, columns=["Over", "Win Probability"])
    curve_df["Win Probability %"] = curve_df["Win Probability"] * 100

    fig_curve = px.line(curve_df, x="Over", y="Win Probability %",
                        title=f"Simulated Chase: {sim_rpo} RPO, {sim_wpo} WPO",
                        color_discrete_sequence=[TEAL], markers=True)
    theme_chart(fig_curve, y_range=[0, 100])
    fig_curve.add_hline(y=50, line_dash="dash", line_color="rgba(255,255,255,0.35)")
    fig_curve.add_vline(x=live_over, line_dash="dot", line_color=GOLD,
                        annotation_text="Current Over", annotation_position="top right",
                        annotation_font_color=TEXT_DIM)
    st.plotly_chart(fig_curve, use_container_width=True)

    st.divider()
    st.markdown("**Historical Win Rate at This Match State**")
    if not live_df.empty:
        bins_df = live_df[
            (live_df["over"] == live_over) &
            (live_df["wickets_fallen"].between(max(0, live_wickets - 1), min(10, live_wickets + 1)))
        ].copy()
        if len(bins_df) > 10:
            bins_df["runs_bin"] = pd.cut(bins_df["runs_scored"], bins=10)
            hist = bins_df.groupby("runs_bin")["batting_team_won"].mean().reset_index()
            hist.columns = ["Runs at this Over", "Historical Win %"]
            hist["Historical Win %"] = hist["Historical Win %"] * 100
            hist["Runs at this Over"] = hist["Runs at this Over"].astype(str)
            fig_hist = px.bar(hist, x="Runs at this Over", y="Historical Win %",
                              color_discrete_sequence=[BLUE],
                              title=f"Historical Win % at Over {live_over} with {live_wickets} wickets down")
            theme_chart(fig_hist)
            fig_hist.add_hline(y=50, line_dash="dash", line_color="rgba(255,255,255,0.35)")
            fig_hist.update_layout(xaxis_tickangle=-30)
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("Not enough historical samples for this exact state.")


# ═══════════════════════════════════════════════════════════════════
# TAB 4 — Model Comparison
# ═══════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("Model Performance Comparison")

    summary = []
    for name, r in model_results.items():
        summary.append({
            "Model": name,
            "Test Accuracy": f"{r['acc']*100:.1f}%",
            "Test AUC": f"{r['auc']:.3f}",
            "CV Accuracy": f"{r['cv']*100:.1f}%",
            "CV Std": f"±{r['cv_std']*100:.1f}%",
        })
    sum_df = pd.DataFrame(summary).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
    st.dataframe(sum_df, use_container_width=True, hide_index=True)

    mc1, mc2 = st.columns(2)

    with mc1:
        acc_df = pd.DataFrame({
            "Model": [r["Model"] for _, r in sum_df.iterrows()],
            "Accuracy": [float(r["Test Accuracy"].strip("%")) for _, r in sum_df.iterrows()],
        })
        fig_acc = px.bar(acc_df, x="Accuracy", y="Model", orientation="h",
                         color="Accuracy", color_continuous_scale="Teal",
                         title="Test Accuracy (%)")
        theme_chart(fig_acc, y_categoryorder="total ascending", x_range=[40, 85])
        st.plotly_chart(fig_acc, use_container_width=True)

    with mc2:
        auc_df = pd.DataFrame({
            "Model": [r["Model"] for _, r in sum_df.iterrows()],
            "AUC": [float(r["Test AUC"]) for _, r in sum_df.iterrows()],
        })
        fig_auc = px.bar(auc_df, x="AUC", y="Model", orientation="h",
                         color="AUC", color_continuous_scale="Blues",
                         title="ROC-AUC Score")
        theme_chart(fig_auc, y_categoryorder="total ascending", x_range=[0.4, 1.0])
        st.plotly_chart(fig_auc, use_container_width=True)

    st.divider()
    st.subheader("Feature Importance (XGBoost / Tree-based)")
    best_name = joblib.load(MODELS_DIR / "best_model.pkl")["best_name"]
    st.caption(f"Best model: **{best_name}**")

    # Get feature importance from best tree-based model
    tree_models = {n: r for n, r in model_results.items()
                   if hasattr(r["model"], "feature_importances_")}
    if tree_models:
        sel_model_name = st.selectbox("Select model for feature importance", list(tree_models.keys()))
        sel_model = tree_models[sel_model_name]["model"]
        FEATURE_COLS = [
            "team1_form", "team2_form", "form_diff", "h2h_team1_winrate",
            "team1_venue_winrate", "team2_venue_winrate", "venue_winrate_diff",
            "team1_season_winrate", "team2_season_winrate", "season_winrate_diff",
            "team1_batting_avg_at_venue", "team2_batting_avg_at_venue",
            "team1_win_streak", "team2_win_streak", "streak_diff",
            "toss_winner_is_team1", "toss_decision_bat", "toss_venue_effect",
        ]
        imp_df = pd.DataFrame({
            "Feature": [FEATURE_LABELS.get(f, f) for f in FEATURE_COLS],
            "Importance": sel_model.feature_importances_,
        }).sort_values("Importance", ascending=False)

        fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale="Teal",
                         title=f"Feature Importance — {sel_model_name}")
        theme_chart(fig_imp, y_categoryorder="total ascending")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.subheader("Why Accuracy Is ~65-72% (and Why That's Expected)")
    st.markdown("""
    IPL matches have genuine **inherent randomness** — player performance on the day, weather, dropped catches, no-balls.
    Unlike chess, past data cannot fully capture these factors.

    A model that achieves **>65% accuracy** on IPL data is considered strong in academic literature.
    Our improvement from **56% (basic features)** to **~65-72% (engineered features)** shows the
    value of principled feature engineering over just throwing more models at raw data.

    | Feature Type | Assignment | This Project |
    |---|---|---|
    | Features used | 6 static | 15 engineered |
    | Best accuracy | 56.4% (SVM) | ~65-72% |
    | H2H record | ❌ | ✅ |
    | Rolling form | ❌ | ✅ |
    | Venue-specific stats | ❌ | ✅ |
    | Live probability model | ❌ | ✅ |
    | Hyperparameter tuning | ❌ | ✅ Optuna |
    | Cross-validation | ❌ | ✅ StratifiedKFold |
    """)


# ═══════════════════════════════════════════════════════════════════
# TAB 5 — Team Analytics
# ═══════════════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("Team Deep Dive")
    valid = matches.dropna(subset=["winner"])

    ta_teams = sorted(set(valid["team1"].tolist() + valid["team2"].tolist()))
    sel_team = st.selectbox("Select Team", ta_teams,
                            index=ta_teams.index("Mumbai Indians") if "Mumbai Indians" in ta_teams else 0)

    st.markdown(
        f"""<div style="display:flex; align-items:center; gap:0.8rem; margin: 0.2rem 0 1.1rem;">
        {team_badge(sel_team, 48)}
        <div style="font-family:'Sora',sans-serif; font-weight:700; font-size:1.15rem; color:#EAEEF6;">{sel_team}</div>
        </div>""",
        unsafe_allow_html=True,
    )

    team_matches = valid[(valid["team1"] == sel_team) | (valid["team2"] == sel_team)].copy()
    team_matches["won"] = team_matches["winner"] == sel_team
    total = len(team_matches)
    wins = team_matches["won"].sum()
    win_rate = wins / total if total > 0 else 0

    kc1, kc2, kc3, kc4 = st.columns(4)
    kc1.metric("Total Matches", total)
    kc2.metric("Total Wins", wins)
    kc3.metric("Win Rate", f"{win_rate*100:.1f}%")
    kc4.metric("Seasons Active", team_matches["season"].nunique())

    ta1, ta2 = st.columns(2)

    with ta1:
        season_perf = team_matches.groupby("season")["won"].agg(["sum", "count"]).reset_index()
        season_perf.columns = ["Season", "Wins", "Matches"]
        season_perf["Win %"] = season_perf["Wins"] / season_perf["Matches"] * 100
        fig_sp = px.bar(season_perf, x="Season", y="Win %", color="Win %",
                        color_continuous_scale="Teal",
                        title=f"{sel_team} — Season Win %")
        theme_chart(fig_sp)
        fig_sp.add_hline(y=50, line_dash="dash", line_color="rgba(255,255,255,0.35)")
        fig_sp.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_sp, use_container_width=True)

    with ta2:
        venue_perf = team_matches.groupby("venue")["won"].agg(["sum", "count"]).reset_index()
        venue_perf.columns = ["Venue", "Wins", "Matches"]
        venue_perf = venue_perf[venue_perf["Matches"] >= 3]
        venue_perf["Win %"] = venue_perf["Wins"] / venue_perf["Matches"] * 100
        venue_perf = venue_perf.sort_values("Win %", ascending=False).head(10)
        fig_vp = px.bar(venue_perf, x="Win %", y="Venue", orientation="h",
                        color="Win %", color_continuous_scale="Blues",
                        title=f"{sel_team} — Win % by Venue (min 3 matches)")
        theme_chart(fig_vp, y_categoryorder="total ascending")
        st.plotly_chart(fig_vp, use_container_width=True)

    st.divider()
    st.subheader(f"Head-to-Head vs All Opponents")
    h2h_rows = []
    opponents = [t for t in ta_teams if t != sel_team]
    for opp in opponents:
        games = valid[
            ((valid["team1"] == sel_team) & (valid["team2"] == opp))
            | ((valid["team1"] == opp) & (valid["team2"] == sel_team))
        ]
        if len(games) == 0:
            continue
        w = (games["winner"] == sel_team).sum()
        l = len(games) - w
        h2h_rows.append({"Opponent": opp, "Played": len(games), "Won": w, "Lost": l,
                         "Win %": f"{w/len(games)*100:.0f}%"})

    h2h_df = pd.DataFrame(h2h_rows).sort_values("Won", ascending=False)
    st.dataframe(h2h_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Toss Impact for This Team")
    toss_team = team_matches.copy()
    toss_team["won_toss"] = (toss_team["toss_winner"] == sel_team)
    toss_impact = toss_team.groupby("won_toss")["won"].mean().reset_index()
    toss_impact["won_toss"] = toss_impact["won_toss"].map({True: "Won Toss", False: "Lost Toss"})
    toss_impact.columns = ["Toss Result", "Match Win Rate"]
    toss_impact["Match Win Rate %"] = toss_impact["Match Win Rate"] * 100
    fig_toss = px.bar(toss_impact, x="Toss Result", y="Match Win Rate %",
                      color="Toss Result", color_discrete_sequence=[TEAL, TEXT_FAINT],
                      title=f"Does Winning Toss Help {sel_team}?")
    theme_chart(fig_toss, showlegend=False, y_range=[0, 100])
    fig_toss.add_hline(y=50, line_dash="dash", line_color="rgba(255,255,255,0.35)")
    st.plotly_chart(fig_toss, use_container_width=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="app-footer">
      <div class="app-footer-line"></div>
      <div class="footer-chips">
        <span>Python</span><span>Pandas</span><span>scikit-learn</span><span>XGBoost</span>
        <span>LightGBM</span><span>Optuna</span><span>Streamlit</span><span>Plotly</span>
      </div>
      <div class="footer-text">Trained on 1,000+ IPL matches (2008–2024) · Test accuracy ~65–72%</div>
    </div>
    """,
    unsafe_allow_html=True,
)
