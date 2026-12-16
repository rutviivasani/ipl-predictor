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
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODELS_DIR = Path(__file__).parent.parent / "models"
DATA_DIR = Path(__file__).parent.parent / "data"

# ── Design tokens (warm cream / coffee palette, kept in sync with .streamlit/config.toml) ──
BG = "#fff1d6"
CARD = "#fffaf0"
CARD2 = "#fff3dc"
BORDER = "rgba(59,42,32,0.14)"
BORDER_STRONG = "rgba(59,42,32,0.26)"
GRID = "rgba(59,42,32,0.08)"
TEXT = "#3b2a20"
TEXT_DIM = "#7a6354"
TEXT_FAINT = "#a08b79"
ACCENT = "#ff9f1c"     # sunny orange-yellow
SUN = "#ffc233"        # floodlight yellow
SKY = "#2f8fdc"        # clear sky blue
BALL = "#e63946"       # cricket-ball red
PITCH = "#2bb673"      # pitch green
DANGER = "#e63946"
SUCCESS = "#2bb673"

# Continuous colour scales (low -> high)
SCALE_AMBER = [[0, "#ffe9a8"], [0.5, "#ff9f1c"], [1, "#e63946"]]
SCALE_COFFEE = [[0, "#d9f3e6"], [0.5, "#2bb673"], [1, "#0b6e4f"]]
SCALE_DIVERGING = [[0, "#e63946"], [0.5, "#fffaf0"], [1, "#2bb673"]]

# ── Global CSS ─────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Homemade+Apple&family=Lora:ital,wght@0,400;0,500;0,600;1,400&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', system-ui, sans-serif; color: #3b2a20; }

[data-testid="stHeader"] { background: transparent; }

/* Layout */
.main .block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stToolbar"] { visibility: hidden; height: 0; }
footer { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* Headings */
h1, h2, h3 { font-family: 'DM Sans', sans-serif !important; font-weight: 700 !important;
  letter-spacing: -0.015em; color: #2a1a10; }
[data-testid="stCaptionContainer"], .stCaption, [data-testid="stCaptionContainer"] p {
  color: #6b5547 !important; opacity: 1 !important; font-family: 'Lora', Georgia, serif !important; font-size: 0.92rem !important; }
.stMarkdown strong { font-weight: 700; color: #2a1a10; }
label p, [data-baseweb="tab"] p, [data-baseweb="radio"] p, div.stButton p { font-family: 'DM Sans', sans-serif !important; }

/* Hero */
.hero { text-align: center; margin: 0.4rem 0 1.6rem; }
.hero h1 { font-size: 2.5rem !important; margin: 0 !important; font-weight: 700 !important; color: #3b2a20; line-height: 1.05; }
.hero-script { display: block; font-family: 'Homemade Apple', cursive; font-weight: 400; color: #e63946;
  font-size: 1.5rem; margin-top: 0.55rem; line-height: 1.4; }
.hero .hero-sub { display: block; font-family: 'Lora', Georgia, serif; font-style: italic; color: #6b5547; font-size: 0.98rem;
  margin: 0.6rem auto 0 !important; width: min(560px, 100%); text-align: center; line-height: 1.5; }

/* Tabs -> quiet underline tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: transparent; padding: 0; border-radius: 0;
  border-bottom: 1px solid rgba(59,42,32,0.18); width: 100%; justify-content: center; margin: 0 0 1.6rem 0; }
.stTabs [data-baseweb="tab"] { height: 46px; padding: 0 18px; color: #7a6354; font-weight: 500;
  font-size: 0.95rem; background: transparent; border-radius: 0; font-family: 'DM Sans', sans-serif; }
.stTabs [data-baseweb="tab"]:hover { color: #3b2a20; background: transparent; }
.stTabs [aria-selected="true"] { color: #3b2a20 !important; font-weight: 700; }
.stTabs [data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #e63946, #ff9f1c) !important; height: 4px !important; border-radius: 4px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* Buttons */
div.stButton > button {
  background: #e63946; color: #fffaf0; border: none; border-radius: 999px; font-weight: 700;
  padding: 0.75rem 1.6rem; letter-spacing: 0.01em; font-family: 'DM Sans', sans-serif;
  box-shadow: 0 10px 24px -10px rgba(230,57,70,0.7); transition: background 0.15s ease, transform 0.15s ease; }
div.stButton > button:hover { background: #ff9f1c; color: #2a1a10; transform: translateY(-1px); }
div.stButton > button:active { transform: translateY(0); }
div.stButton > button p { font-family: 'DM Sans', sans-serif; }

/* Metrics */
div[data-testid="stMetric"] { background: #fffaf0; border: 1px solid rgba(59,42,32,0.14);
  border-radius: 16px; padding: 0.95rem 1.1rem; box-shadow: 0 6px 18px -14px rgba(59,42,32,0.5); }
div[data-testid="stMetricLabel"] { color: #7a6354 !important; font-size: 0.74rem !important;
  text-transform: uppercase; letter-spacing: 0.07em; font-weight: 700 !important; font-family: 'DM Sans', sans-serif; }
div[data-testid="stMetricValue"] { font-family: 'DM Sans', sans-serif !important; font-weight: 700 !important; color: #2a1a10; }

/* Plotly chart cards */
div[data-testid="stPlotlyChart"] { background: #fffaf0; border: 1px solid rgba(59,42,32,0.14);
  border-radius: 16px; padding: 0.7rem 0.7rem 0.2rem; box-shadow: 0 8px 24px -16px rgba(59,42,32,0.55);
  box-sizing: border-box !important; overflow: hidden !important; }
div[data-testid="stPlotlyChart"] > div { box-sizing: border-box !important; }

/* Dataframes */
div[data-testid="stDataFrame"] { border-radius: 16px; overflow: hidden; border: 1px solid rgba(59,42,32,0.14); }

/* Inputs */
.stSelectbox label, .stRadio label, .stSlider label, .stNumberInput label, .stMultiSelect label {
  font-weight: 700 !important; color: #5a4234 !important; font-size: 0.85rem !important; font-family: 'DM Sans', sans-serif !important; }
div[data-baseweb="select"] > div { background: #fffaf0 !important; border-radius: 12px !important;
  border-color: rgba(59,42,32,0.18) !important; }
div[data-baseweb="input"], div[data-testid="stNumberInput"] input { background: #fffaf0 !important; border-radius: 12px !important; }

/* Alerts */
div[data-testid="stAlert"] { border-radius: 14px; border: 1px solid rgba(59,42,32,0.18); background: #fffaf0; }

/* Dividers */
hr { border-color: rgba(59,42,32,0.14) !important; margin: 2rem 0 !important; }

/* Markdown tables (Model Comparison explainer) */
.stMarkdown table { border-collapse: collapse; width: 100%; }
.stMarkdown table th { background: #fff3dc; color: #2a1a10; font-family: 'DM Sans', sans-serif;
  font-weight: 700; padding: 0.55rem 0.8rem; border-bottom: 1px solid rgba(59,42,32,0.26); }
.stMarkdown table td { padding: 0.5rem 0.8rem; border-bottom: 1px solid rgba(59,42,32,0.10); color: #5a4234; }

/* Winner reveal card */
.winner-card { text-align: center; background: #fffaf0; border: 1px solid rgba(59,42,32,0.14);
  border-radius: 18px; padding: 1.6rem 1rem 1.4rem; margin-bottom: 0.9rem;
  box-shadow: 0 10px 28px -18px rgba(59,42,32,0.6); }
.winner-label { color: #7a6354; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em;
  font-weight: 700; margin-bottom: 0.7rem; }
.winner-name { font-family: 'Lora', Georgia, serif; font-weight: 600; font-size: 1.5rem; color: #2a1a10; line-height: 1.2; }

/* Team stamps: flat ring + initials, no gradients */
.team-badge { border-radius: 50%; display: flex; align-items: center; justify-content: center;
  background: #fffaf0; border: 3px solid var(--tc); color: #3b2a20;
  font-family: 'DM Sans', sans-serif; font-weight: 700; letter-spacing: 0.02em;
  box-shadow: inset 0 0 0 3px #fffaf0, inset 0 0 0 4px rgba(59,42,32,0.22); flex-shrink: 0; }

/* Matchup banner (Predictor tab) */
.matchup-banner { display: flex; align-items: center; justify-content: center; gap: 2.6rem;
  background: #fffaf0; border: 1px solid rgba(59,42,32,0.14); border-radius: 20px; padding: 1.7rem 1rem;
  margin: 0.3rem 0 1.4rem; box-shadow: 0 10px 28px -20px rgba(59,42,32,0.6); }
.matchup-team { display: flex; flex-direction: column; align-items: center; gap: 0.65rem; }
.matchup-team-name { font-family: 'DM Sans', sans-serif; font-weight: 700; font-size: 0.9rem;
  color: #3b2a20; text-align: center; max-width: 160px; }
.matchup-vs { font-family: 'DM Sans', sans-serif; font-weight: 700; font-size: 0.95rem; letter-spacing: 0.2em; color: #e63946; }

/* Footer */
.app-footer { margin-top: 2.6rem; text-align: center; }
.app-footer-line { height: 1px; background: rgba(59,42,32,0.16); margin-bottom: 1.3rem; }
.footer-chips { display: flex; gap: 0.4rem; justify-content: center; flex-wrap: wrap; margin-bottom: 0.7rem; }
.footer-chips span { background: #fffaf0; border: 1px solid rgba(59,42,32,0.14); color: #5a4234;
  padding: 0.3rem 0.75rem; border-radius: 999px; font-size: 0.72rem; font-weight: 500; }
.footer-text { color: #7a6354; font-size: 0.78rem; font-family: 'Lora', Georgia, serif; }

/* Stadium backdrop: floodlights + cricket balls (fixed, behind content) */
.stApp, [data-testid="stAppViewContainer"] {
  background-color: #fff1d6;
  background-image:
    radial-gradient(ellipse 45% 40% at 6% 0%, rgba(255,246,200,0.95), transparent 70%),
    radial-gradient(ellipse 45% 40% at 94% 0%, rgba(255,246,200,0.95), transparent 70%),
    linear-gradient(180deg, #bfe1fb 0%, #e8f2ee 22%, #fff1d6 48%, #ffe3b3 100%);
  background-attachment: fixed;
}
.decor { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.decor .rig { position: absolute; top: 14px; width: 150px; height: 96px; background: url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%20150%2096%22%3E%3Crect%20x%3D%223%22%20y%3D%223%22%20width%3D%22144%22%20height%3D%2280%22%20rx%3D%2210%22%20fill%3D%22%234a3a30%22/%3E%3Ccircle%20cx%3D%2226%22%20cy%3D%2224%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2250%22%20cy%3D%2224%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2274%22%20cy%3D%2224%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2298%22%20cy%3D%2224%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%22122%22%20cy%3D%2224%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2226%22%20cy%3D%2250%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2250%22%20cy%3D%2250%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2274%22%20cy%3D%2250%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2298%22%20cy%3D%2250%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%22122%22%20cy%3D%2250%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2226%22%20cy%3D%2276%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2250%22%20cy%3D%2276%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2274%22%20cy%3D%2276%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%2298%22%20cy%3D%2276%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Ccircle%20cx%3D%22122%22%20cy%3D%2276%22%20r%3D%229%22%20fill%3D%22%23fff6c8%22/%3E%3Crect%20x%3D%2268%22%20y%3D%2283%22%20width%3D%2214%22%20height%3D%2213%22%20fill%3D%22%234a3a30%22/%3E%3C/svg%3E") center/contain no-repeat;
  filter: drop-shadow(0 0 22px rgba(255,236,150,0.95)); }
.decor .rig.l { left: 3%; }
.decor .rig.r { right: 3%; }
.decor .beam { position: absolute; top: 60px; width: 52vw; height: 130vh; opacity: .55; filter: blur(14px);
  background: linear-gradient(180deg, rgba(255,243,176,0.85), rgba(255,243,176,0) 70%); }
.decor .beam.l { left: -4%; transform-origin: 8% 0; transform: rotate(-24deg); clip-path: polygon(10% 0, 28% 0, 96% 100%, 0 100%); }
.decor .beam.r { right: -4%; transform-origin: 92% 0; transform: rotate(24deg); clip-path: polygon(72% 0, 90% 0, 100% 100%, 4% 100%); }
.decor .grass { position: absolute; left: 0; right: 0; bottom: 0; height: 90px;
  background: linear-gradient(180deg, rgba(43,182,115,0), rgba(43,182,115,0.28)); }
.main .block-container, [data-testid="stMainBlockContainer"] { position: relative; z-index: 1; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """
    <div class="decor">
      <div class="beam l"></div><div class="beam r"></div>
      <div class="rig l"></div><div class="rig r"></div>
      <div class="grass"></div>
    </div>
    """,
    unsafe_allow_html=True,
)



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
    "Mumbai Indians": "#1d6fd1",
    "Chennai Super Kings": "#ffc20e",
    "Royal Challengers Bangalore": "#e11d2e",
    "Kolkata Knight Riders": "#6b3fa0",
    "Delhi Capitals": "#1f9bd7",
    "Delhi Daredevils": "#1f9bd7",
    "Rajasthan Royals": "#ec3b94",
    "Punjab Kings": "#f26a4f",
    "Kings XI Punjab": "#f26a4f",
    "Sunrisers Hyderabad": "#ff7a1a",
    "Gujarat Titans": "#243b7a",
    "Lucknow Super Giants": "#c4326b",
    "Deccan Chargers": "#d9a02b",
    "Kochi Tuskers Kerala": "#14a09a",
    "Rising Pune Supergiant": "#a8452f",
    "Rising Pune Supergiants": "#a8452f",
    "Pune Warriors": "#3d7ab5",
    "Gujarat Lions": "#f2561d",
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
    """Flat team stamp: ring in the team colour + initials. No third-party logos."""
    color = TEAM_COLORS.get(name, ACCENT)
    abbr = team_abbr(name)
    font_size = round(size * 0.30)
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
        font=dict(family="DM Sans, sans-serif", color=TEXT, size=12),
        title_font=dict(family="DM Sans, sans-serif", size=15, color=TEXT),
        margin=dict(t=48, b=36, l=10, r=34),
        hoverlabel=dict(bgcolor=CARD2, font_family="DM Sans, sans-serif", font_color=TEXT, bordercolor=BORDER),
        legend=dict(font=dict(color=TEXT_DIM, size=11)),
    )
    if height:
        layout_kwargs["height"] = height
    if showlegend is not None:
        layout_kwargs["showlegend"] = showlegend
    if y_categoryorder:
        layout_kwargs["yaxis"] = {"categoryorder": y_categoryorder}
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(automargin=True, gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=11))
    fig.update_yaxes(automargin=True, gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=11))
    if x_range:
        fig.update_xaxes(range=x_range)
    if y_range:
        fig.update_yaxes(range=y_range)
    return fig


def gauge(prob, title="Win Probability"):
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=prob * 100,
        title={"text": title, "font": {"size": 14, "family": "DM Sans, sans-serif", "color": TEXT_DIM}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0, "showticklabels": False},
            "bar": {"color": ACCENT if prob >= 0.5 else DANGER, "thickness": 0.3},
            "bgcolor": "rgba(59,42,32,0.05)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(180,71,47,0.14)"},
                {"range": [40, 60], "color": "rgba(240,181,74,0.18)"},
                {"range": [60, 100], "color": "rgba(95,122,63,0.16)"},
            ],
            "threshold": {"line": {"color": TEXT_DIM, "width": 2}, "thickness": 0.75, "value": 50},
        },
    ))
    fig.add_annotation(x=0.5, y=0.06, xref="paper", yref="paper", showarrow=False,
                       text=f"<b>{prob * 100:.1f}%</b>", font=dict(size=30, family="DM Sans, sans-serif", color=TEXT))
    fig.update_layout(
        height=250,
        margin=dict(t=48, b=34, l=24, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=TEXT),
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
      <h1>IPL Match Predictor</h1>
      <span class="hero-script">who wins, ball by ball</span>
      <p class="hero-sub">A win-probability engine trained on 2008–2024 ball-by-ball IPL data,
      built with XGBoost, LightGBM and Optuna.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not models_ready:
    st.error("Models failed to load. See the error details below — likely a package version mismatch.")
    st.exception(load_error)
    st.stop()

tabs = st.tabs(["EDA Explorer", "Pre-Match Predictor", "Live Win Probability", "Model Comparison", "Team Analytics"])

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
                      color_discrete_sequence=[SKY, ACCENT],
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
                      color="Matches", color_continuous_scale=SCALE_AMBER,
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
        fig5 = px.imshow(h2h_df, text_auto=True, color_continuous_scale=SCALE_DIVERGING,
                         zmin=0, zmax=100, title="Win % (row team beats column team)")
        theme_chart(fig5, height=450)
        st.plotly_chart(fig5, use_container_width=True)

    st.divider()
    st.subheader("Result Margin Distribution")
    rc1, rc2 = st.columns(2)
    with rc1:
        runs_wins = valid[valid["result"] == "runs"].dropna(subset=["result_margin"])
        fig6 = px.histogram(runs_wins, x="result_margin", nbins=30, color_discrete_sequence=[SKY],
                            title="Win by Runs — Margin Distribution")
        theme_chart(fig6)
        st.plotly_chart(fig6, use_container_width=True)
    with rc2:
        wkt_wins = valid[valid["result"] == "wickets"].dropna(subset=["result_margin"])
        fig7 = px.histogram(wkt_wins, x="result_margin", nbins=10, color_discrete_sequence=[ACCENT],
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
                    <div class="winner-name">{winner}</div>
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
            fig_bar.add_trace(go.Bar(name=team_abbr(team1), x=[t1p * 100], y=[""], orientation="h",
                                     marker_color=TEAM_COLORS.get(team1, SKY), text=f"{t1p*100:.1f}%",
                                     textposition="inside"))
            fig_bar.add_trace(go.Bar(name=team_abbr(team2), x=[t2p * 100], y=[""], orientation="h",
                                     marker_color=TEAM_COLORS.get(team2, ACCENT), text=f"{t2p*100:.1f}%",
                                     textposition="inside"))
            theme_chart(fig_bar, height=80, showlegend=True)
            fig_bar.update_layout(barmode="stack", margin=dict(t=5, b=5, l=5, r=110))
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
                                             fill="toself", name=team_abbr(team1),
                                             line_color=TEAM_COLORS.get(team1, SKY)))
        fig_radar.add_trace(go.Scatterpolar(r=t2_vals + [t2_vals[0]], theta=cats + [cats[0]],
                                             fill="toself", name=team_abbr(team2),
                                             line_color=TEAM_COLORS.get(team2, ACCENT)))
        theme_chart(fig_radar, height=350)
        fig_radar.update_layout(polar=dict(
            bgcolor="rgba(59,42,32,0.04)",
            radialaxis=dict(range=[0, 1], gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=9)),
            angularaxis=dict(gridcolor=GRID, linecolor=BORDER, tickfont=dict(color=TEXT_DIM, size=10)),
        ), margin=dict(t=48, b=36, l=10, r=120))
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
                        color_discrete_sequence=[ACCENT], markers=True)
    theme_chart(fig_curve, y_range=[0, 100])
    fig_curve.add_hline(y=50, line_dash="dash", line_color="rgba(59,42,32,0.45)")
    fig_curve.add_vline(x=live_over, line_dash="dot", line_color=SUN,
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
                              color_discrete_sequence=[SKY],
                              title=f"Historical Win % at Over {live_over} with {live_wickets} wickets down")
            theme_chart(fig_hist)
            fig_hist.add_hline(y=50, line_dash="dash", line_color="rgba(59,42,32,0.45)")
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
                         color="Accuracy", color_continuous_scale=SCALE_AMBER,
                         title="Test Accuracy (%)")
        theme_chart(fig_acc, y_categoryorder="total ascending", x_range=[40, 85])
        st.plotly_chart(fig_acc, use_container_width=True)

    with mc2:
        auc_df = pd.DataFrame({
            "Model": [r["Model"] for _, r in sum_df.iterrows()],
            "AUC": [float(r["Test AUC"]) for _, r in sum_df.iterrows()],
        })
        fig_auc = px.bar(auc_df, x="AUC", y="Model", orientation="h",
                         color="AUC", color_continuous_scale=SCALE_COFFEE,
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
                         color="Importance", color_continuous_scale=SCALE_AMBER,
                         title=f"Feature Importance — {sel_model_name}")
        theme_chart(fig_imp, y_categoryorder="total ascending")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.subheader("Why Accuracy Is Close to a Coin Flip (and Why That's Expected)")
    _best_name = max(model_results, key=lambda k: model_results[k]["acc"])
    _best_acc = model_results[_best_name]["acc"] * 100
    st.markdown(f"""
    IPL matches have genuine **inherent randomness**: player form on the day, toss, weather,
    dropped catches. Past data cannot fully capture these factors.

    On a **time-based test split**, the best pre-match model here is **{_best_name}** at
    **{_best_acc:.1f}% accuracy**, only a little above a 50% coin flip. The simpler models
    did better than the tree ensembles, which usually means the extra complexity was
    fitting noise in a small dataset (about 1,090 matches).

    | What was done | Status |
    |---|---|
    | Head-to-head record | ✅ |
    | Rolling team form | ✅ |
    | Venue-specific stats | ✅ |
    | Hyperparameter tuning | ✅ Optuna |
    | Time-based train/test split | ✅ |
    | Live win-probability model | ✅ (over-by-over, chase only) |

    **Honest limits:** cross-validation inside training is shuffled, not temporal, and the
    venue batting average uses the full dataset, so small leaks are possible. Treat the
    pre-match output as a rough estimate, not a bet.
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
        <div style="font-family:'DM Sans',sans-serif; font-weight:700; font-size:1.25rem; color:#2a1a10;">{sel_team}</div>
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
                        color_continuous_scale=SCALE_AMBER,
                        title=f"{sel_team} — Season Win %")
        theme_chart(fig_sp, y_range=[0, 100])
        fig_sp.add_hline(y=50, line_dash="dash", line_color="rgba(59,42,32,0.45)")
        fig_sp.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_sp, use_container_width=True)

    with ta2:
        venue_perf = team_matches.groupby("venue")["won"].agg(["sum", "count"]).reset_index()
        venue_perf.columns = ["Venue", "Wins", "Matches"]
        venue_perf = venue_perf[venue_perf["Matches"] >= 3]
        venue_perf["Win %"] = venue_perf["Wins"] / venue_perf["Matches"] * 100
        venue_perf = venue_perf.sort_values("Win %", ascending=False).head(10)
        fig_vp = px.bar(venue_perf, x="Win %", y="Venue", orientation="h",
                        color="Win %", color_continuous_scale=SCALE_COFFEE,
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
                      color="Toss Result", color_discrete_sequence=[ACCENT, TEXT_FAINT],
                      title=f"Does Winning Toss Help {sel_team}?")
    theme_chart(fig_toss, showlegend=False, y_range=[0, 100])
    fig_toss.add_hline(y=50, line_dash="dash", line_color="rgba(59,42,32,0.45)")
    st.plotly_chart(fig_toss, use_container_width=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
best_acc = max(v["acc"] for v in model_results.values()) * 100
st.markdown(
    f"""
    <div class="app-footer">
      <div class="app-footer-line"></div>
      <div class="footer-chips">
        <span>Python</span><span>Pandas</span><span>scikit-learn</span><span>XGBoost</span>
        <span>LightGBM</span><span>Optuna</span><span>Streamlit</span><span>Plotly</span>
      </div>
      <div class="footer-text">Trained on 1,000+ IPL matches (2008–2024) · Best pre-match test accuracy {best_acc:.1f}%</div>
    </div>
    """,
    unsafe_allow_html=True,
)
