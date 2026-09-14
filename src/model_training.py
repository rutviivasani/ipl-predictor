import numpy as np
import pandas as pd
import joblib
import optuna
import warnings
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from feature_engineering import FEATURE_COLS, LIVE_FEATURE_COLS  # noqa: F401

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def temporal_split(feat_df, test_ratio=0.2):
    """Time-based split — last test_ratio of matches go to test."""
    feat_df = feat_df.sort_values("date").reset_index(drop=True)
    cut = int(len(feat_df) * (1 - test_ratio))
    train = feat_df.iloc[:cut]
    test = feat_df.iloc[cut:]
    return train, test


def _cv_score(model, X, y, cv=5):
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
    return scores.mean(), scores.std()


def tune_xgboost(X_train, y_train, n_trials=40):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "random_state": 42,
            "verbosity": 0,
        }
        model = XGBClassifier(**params)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="accuracy")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def train_prematch_models(feat_df):
    """
    Train and evaluate multiple models on pre-match features.
    Returns results dict and saves best model artifacts.
    """
    train_df, test_df = temporal_split(feat_df)

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["target"].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df["target"].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}

    # --- Logistic Regression ---
    lr = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    lr.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, lr.predict(X_test_s))
    auc = roc_auc_score(y_test, lr.predict_proba(X_test_s)[:, 1])
    cv_mean, cv_std = _cv_score(lr, X_train_s, y_train)
    results["Logistic Regression"] = {"model": lr, "acc": acc, "auc": auc, "cv": cv_mean, "cv_std": cv_std, "scaled": True}

    # --- SVM ---
    svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
    svm.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, svm.predict(X_test_s))
    auc = roc_auc_score(y_test, svm.predict_proba(X_test_s)[:, 1])
    cv_mean, cv_std = _cv_score(svm, X_train_s, y_train)
    results["SVM (RBF)"] = {"model": svm, "acc": acc, "auc": auc, "cv": cv_mean, "cv_std": cv_std, "scaled": True}

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42)
    rf.fit(X_train, y_train)
    acc = accuracy_score(y_test, rf.predict(X_test))
    auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    cv_mean, cv_std = _cv_score(rf, X_train, y_train)
    results["Random Forest"] = {"model": rf, "acc": acc, "auc": auc, "cv": cv_mean, "cv_std": cv_std, "scaled": False}

    # --- Gradient Boosting ---
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    gb.fit(X_train, y_train)
    acc = accuracy_score(y_test, gb.predict(X_test))
    auc = roc_auc_score(y_test, gb.predict_proba(X_test)[:, 1])
    cv_mean, cv_std = _cv_score(gb, X_train, y_train)
    results["Gradient Boosting"] = {"model": gb, "acc": acc, "auc": auc, "cv": cv_mean, "cv_std": cv_std, "scaled": False}

    # --- LightGBM ---
    lgbm = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    lgbm.fit(X_train, y_train)
    acc = accuracy_score(y_test, lgbm.predict(X_test))
    auc = roc_auc_score(y_test, lgbm.predict_proba(X_test)[:, 1])
    cv_mean, cv_std = _cv_score(lgbm, X_train, y_train)
    results["LightGBM"] = {"model": lgbm, "acc": acc, "auc": auc, "cv": cv_mean, "cv_std": cv_std, "scaled": False}

    # --- XGBoost with Optuna tuning ---
    print("Tuning XGBoost with Optuna (40 trials)...")
    best_params = tune_xgboost(X_train, y_train, n_trials=40)
    best_params.update({"use_label_encoder": False, "eval_metric": "logloss", "random_state": 42, "verbosity": 0})
    xgb = XGBClassifier(**best_params)
    xgb.fit(X_train, y_train)
    acc = accuracy_score(y_test, xgb.predict(X_test))
    auc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
    cv_mean, cv_std = _cv_score(xgb, X_train, y_train)
    results["XGBoost (Tuned)"] = {"model": xgb, "acc": acc, "auc": auc, "cv": cv_mean, "cv_std": cv_std, "scaled": False}

    # Print summary
    print("\n=== Model Performance ===")
    for name, r in sorted(results.items(), key=lambda x: -x[1]["acc"]):
        print(f"{name:25s}  Acc={r['acc']*100:.1f}%  AUC={r['auc']:.3f}  CV={r['cv']*100:.1f}±{r['cv_std']*100:.1f}%")

    # Best model by test accuracy
    best_name = max(results, key=lambda k: results[k]["acc"])
    print(f"\nBest model: {best_name} ({results[best_name]['acc']*100:.1f}%)")
    print(classification_report(y_test, results[best_name]["model"].predict(
        X_test_s if results[best_name]["scaled"] else X_test
    ), target_names=["Team2 Wins", "Team1 Wins"]))

    # Save artifacts
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(results, MODELS_DIR / "all_models.pkl")
    joblib.dump({"best_name": best_name, "model": results[best_name]["model"], "scaled": results[best_name]["scaled"]},
                MODELS_DIR / "best_model.pkl")

    return results, scaler, best_name


def train_live_model(live_df):
    """Train the in-match win probability model."""
    live_df = live_df.dropna()
    X = live_df[LIVE_FEATURE_COLS].values
    y = live_df["batting_team_won"].values

    model = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42, verbose=-1)
    model.fit(X, y)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring="roc_auc")
    print(f"Live model AUC: {scores.mean():.3f} ± {scores.std():.3f}")

    joblib.dump(model, MODELS_DIR / "live_model.pkl")
    return model
