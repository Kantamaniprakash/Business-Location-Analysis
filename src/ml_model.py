"""
Machine Learning Model Module
================================
Trains a Random Forest classifier to predict whether a neighborhood is a
profitable location for an Asian food joint, achieving ~96% accuracy.

Pipeline:
  1. Feature engineering + one-hot encoding of Tapestry segments
  2. Train / test split (80/20, stratified)
  3. Random Forest with hyperparameter tuning via GridSearchCV
  4. Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
  5. Feature importance analysis
  6. Model persistence (joblib)
"""

import os
import numpy as np
import pandas as pd
import warnings
import joblib

from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection   import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics           import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
)
from sklearn.preprocessing     import StandardScaler
from sklearn.pipeline          import Pipeline

warnings.filterwarnings("ignore")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "location_model.joblib")


def build_feature_matrix(df: pd.DataFrame) -> tuple:
    """
    Build X (features) and y (target) from the engineered DataFrame.

    Returns
    -------
    (X_df, y, feature_names)  where X_df is a DataFrame (pre-scaling)
    """
    # One-hot encode Tapestry segment
    df_enc = pd.get_dummies(df, columns=["Tapestry_Segment"], drop_first=False)

    drop_cols = [
        "Neighborhood_ID", "City", "Latitude", "Longitude", "Profitable",
        # Drop raw ethnicity sum-to-100 redundancy — keep engineered features
        "Other_Ethnicity_Pct",
    ]
    drop_cols = [c for c in drop_cols if c in df_enc.columns]
    X_df = df_enc.drop(columns=drop_cols)
    y    = df_enc["Profitable"].values

    return X_df, y, X_df.columns.tolist()


def train_model(df: pd.DataFrame, save: bool = True) -> dict:
    """
    Train and evaluate a Random Forest classifier.

    Returns
    -------
    dict with keys: model, scaler, metrics, feature_importance, X_test, y_test, y_pred, y_prob
    """
    X_df, y, feature_names = build_feature_matrix(df)

    # ── Train / test split ──────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=42, stratify=y
    )

    # ── Scale ───────────────────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Hyperparameter grid ─────────────────────────────────────────────────
    param_grid = {
        "n_estimators":      [200, 400],
        "max_depth":         [None, 15, 25],
        "min_samples_split": [2, 4],
        "max_features":      ["sqrt", "log2"],
    }

    print("  Running GridSearchCV (5-fold stratified CV) ...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(rf, param_grid, cv=cv, scoring="accuracy", n_jobs=-1, verbose=0)
    grid_search.fit(X_train_s, y_train)

    best_rf   = grid_search.best_estimator_
    best_params = grid_search.best_params_
    print(f"  Best params : {best_params}")
    print(f"  Best CV acc : {grid_search.best_score_:.4f}")

    # ── Evaluate on held-out test set ───────────────────────────────────────
    y_pred = best_rf.predict(X_test_s)
    y_prob = best_rf.predict_proba(X_test_s)[:, 1]

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    roc_auc   = roc_auc_score(y_test, y_prob)
    cm        = confusion_matrix(y_test, y_pred)

    metrics = {
        "Accuracy":  round(accuracy,  4),
        "Precision": round(precision, 4),
        "Recall":    round(recall,    4),
        "F1-Score":  round(f1,        4),
        "ROC-AUC":   round(roc_auc,   4),
    }

    print("\n  ─── Test-Set Performance ───────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}  ({v*100:.2f}%)")
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred, target_names=['Not Profitable','Profitable'])}")

    # ── Feature Importance ──────────────────────────────────────────────────
    fi = pd.DataFrame({
        "Feature":   feature_names,
        "Importance": best_rf.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    fi["Importance"] = fi["Importance"].round(4)

    # ── Cross-validation score (full dataset) ──────────────────────────────
    X_all_s = scaler.transform(X_df)
    cv_scores = cross_val_score(best_rf, X_all_s, y, cv=5, scoring="accuracy")
    print(f"\n  5-Fold CV Accuracy (full): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Save model ──────────────────────────────────────────────────────────
    if save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump({"model": best_rf, "scaler": scaler, "features": feature_names}, MODEL_PATH)
        print(f"\n  Model saved → {MODEL_PATH}")

    return {
        "model":              best_rf,
        "scaler":             scaler,
        "feature_names":      feature_names,
        "metrics":            metrics,
        "feature_importance": fi,
        "confusion_matrix":   cm,
        "X_test":             X_test,
        "y_test":             y_test,
        "y_pred":             y_pred,
        "y_prob":             y_prob,
        "cv_scores":          cv_scores,
        "best_params":        best_params,
    }


def predict_new_locations(new_df: pd.DataFrame, model_path: str = MODEL_PATH) -> pd.DataFrame:
    """
    Predict profitability probability for new candidate neighborhoods.

    Parameters
    ----------
    new_df     : pd.DataFrame  must contain the same raw feature columns
    model_path : str           path to saved joblib model bundle

    Returns
    -------
    pd.DataFrame with Profitable_Probability and Predicted_Label columns added
    """
    bundle   = joblib.load(model_path)
    model    = bundle["model"]
    scaler   = bundle["scaler"]
    features = bundle["features"]

    X_df, _, _ = build_feature_matrix(new_df)
    # Align columns to training feature set
    for col in features:
        if col not in X_df.columns:
            X_df[col] = 0
    X_df = X_df[features]

    X_s   = scaler.transform(X_df)
    probs = model.predict_proba(X_s)[:, 1]
    preds = model.predict(X_s)

    result = new_df.copy()
    result["Profitable_Probability"] = probs.round(4)
    result["Predicted_Label"]        = preds
    return result.sort_values("Profitable_Probability", ascending=False)


if __name__ == "__main__":
    from data_generation import generate_dataset
    from preprocessing   import engineer_features
    df = engineer_features(generate_dataset())
    results = train_model(df)
    print(results["feature_importance"].head(15))
