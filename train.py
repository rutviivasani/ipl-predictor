"""
Run this once to build features and train all models.
Saved artifacts go to models/ and are loaded by the Streamlit app.

Usage:
    python train.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
from feature_engineering import build_match_features, build_live_model_data
from model_training import train_prematch_models, train_live_model
import joblib

DATA_DIR = Path(__file__).parent / "data"
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

print("Loading data...")
matches = pd.read_csv(DATA_DIR / "matches.csv")
deliveries = pd.read_csv(DATA_DIR / "deliveries.csv.zip")
print(f"  matches: {matches.shape}  deliveries: {deliveries.shape}")

print("\nBuilding pre-match features (this takes ~30s)...")
feat_df = build_match_features(matches, deliveries)
joblib.dump(feat_df, MODELS_DIR / "feat_df.pkl")
print(f"  Feature matrix: {feat_df.shape}")

print("\nTraining pre-match models...")
results, scaler, best_name = train_prematch_models(feat_df)

print("\nBuilding live match dataset...")
live_df = build_live_model_data(matches, deliveries)
joblib.dump(live_df, MODELS_DIR / "live_df.pkl")
print(f"  Live samples: {live_df.shape}")

print("\nTraining live win probability model...")
train_live_model(live_df)

print("\nAll done. Run: streamlit run app/streamlit_app.py")
