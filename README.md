# IPL Match Predictor

A Streamlit app that predicts IPL match outcomes before the toss and estimates the chasing team's win probability ball by ball during a run chase. It also has exploratory charts, a model comparison and a per-team deep dive.

**Live demo:** https://ipl-predictor-rutviivasani.streamlit.app/ (free hosting: if it has been idle, the first load can take a minute to wake up)

![EDA Explorer](docs/screenshots/screen-eda.png)

## What it does

| Tab | What you get |
|---|---|
| **EDA Explorer** | All-time wins, toss impact, season trends, venues, a head-to-head matrix and result margins |
| **Pre-Match Predictor** | Pick two teams, a venue and the toss. Get a win probability, the key factors behind it and a radar of the team features |
| **Live Win Probability** | Enter target, runs, wickets and overs for a 2nd-innings chase. Get a live gauge, required vs current run rate and a simulated win curve |
| **Model Comparison** | Six models side by side on accuracy and AUC, plus feature importance |
| **Team Analytics** | One team's record by season and venue, and head-to-head against every opponent |

![Pre-Match Predictor](docs/screenshots/screen-prematch.png)
![Live Win Probability](docs/screenshots/screen-live.png)

## Data

- `data/matches.csv`: 1,095 IPL matches, 2007/08 to 2024 (1,090 with a result)
- `data/deliveries.csv.zip`: about 260,000 ball-by-ball records

## How it works

**Pre-match model**
- 18 features per match: recent form, head-to-head record, venue win rate, season win rate, batting average at the venue, win streaks and toss effects. All except the venue batting average use only matches played before that match.
- Six models are trained: Logistic Regression, SVM (RBF), Random Forest, Gradient Boosting, LightGBM and XGBoost (tuned with Optuna, 40 trials).
- Evaluation uses a **time-based split**: the earliest 80% of matches train the model, the latest 20% test it.

**Live model**
- One LightGBM classifier trained on 21,800 game states, sampled at the end of every over of a chase.
- Inputs: over, runs, wickets, target, runs and balls remaining, required and current run rate.

## Results

Measured on the held-out latest 20% of matches:

| Model | Test accuracy | Test AUC |
|---|---|---|
| **Logistic Regression (best)** | **53.7%** | **0.585** |
| SVM (RBF) | 53.2% | 0.511 |
| XGBoost (tuned) | 50.5% | 0.479 |
| Random Forest | 47.7% | 0.471 |
| Gradient Boosting | 47.2% | 0.487 |
| LightGBM | 43.6% | 0.467 |

## Known limitations

- **Pre-match prediction is only slightly better than a coin flip.** Best accuracy is 53.7% and the best AUC is 0.585. Cricket has a lot of randomness, and these features carry little signal. Several models score below 50% on the test set, so their differences are mostly noise.
- **The venue batting-average feature is computed over the whole dataset,** including matches after the one being predicted, so it leaks a little future information.
- **Cross-validation inside training is shuffled, not time-ordered,** so those CV numbers are optimistic compared with the time-based test split above.
- **The live model's score is likely too high.** It was checked with shuffled cross-validation on game states, so states from the same match appear in both training and validation. It can look more confident than it should, for example 86.6% for a chase of 100 off 60 balls at 80/2. A proper check would split by match.

## Run it locally

```bash
git clone https://github.com/rutviivasani/ipl-predictor.git
cd ipl-predictor
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Tested on Python 3.13. The trained models are already in `models/`. To retrain everything (a few minutes):

```bash
python train.py
```

## Project layout

```
app/streamlit_app.py      Streamlit app (all five tabs)
src/feature_engineering.py  Builds pre-match and live features
src/model_training.py     Trains and tunes the models
src/predictor.py          Prediction logic used by the app
train.py                  One command to rebuild features and models
models/                   Saved trained models
data/                     Match and ball-by-ball data
.streamlit/config.toml    Theme
```

## Built with

Python, pandas, scikit-learn, XGBoost, LightGBM, Optuna, Streamlit, Plotly.

Built by Rutvi Vasani.
