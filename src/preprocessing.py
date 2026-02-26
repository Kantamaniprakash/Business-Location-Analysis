"""
Preprocessing & Feature Engineering Module
============================================
- Encodes categorical variables (Tapestry segments)
- Engineers composite features used by the ML model
- Applies demographic filters for site-selection shortlisting
- Scales numeric features for model training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ── Filter thresholds (mirrors ArcGIS Business Analyst site criteria) ──────────
DEFAULT_FILTERS = {
    "min_asian_pct":        10.0,   # ≥10% Asian population
    "min_median_income":    45_000, # ≥$45,000 median household income
    "min_foot_traffic":     0.35,   # ≥0.35 foot traffic score (0–1)
    "max_competitor_density": 12,   # ≤12 competing Asian restaurants nearby
    "min_pct_18_34":        18.0,   # ≥18% aged 18–34 (core dining demographic)
}


def apply_filters(df: pd.DataFrame, filters: dict = None) -> pd.DataFrame:
    """
    Apply site-selection filters to shortlist candidate neighborhoods.

    Parameters
    ----------
    df      : pd.DataFrame  raw demographic dataset
    filters : dict          override DEFAULT_FILTERS

    Returns
    -------
    pd.DataFrame  filtered subset
    """
    f = {**DEFAULT_FILTERS, **(filters or {})}
    mask = (
        (df["Asian_Pct"]            >= f["min_asian_pct"])
        & (df["Median_HH_Income"]   >= f["min_median_income"])
        & (df["Foot_Traffic_Score"] >= f["min_foot_traffic"])
        & (df["Competitor_Density"] <= f["max_competitor_density"])
        & (df["Pct_Age_18_34"]      >= f["min_pct_18_34"])
    )
    filtered = df[mask].copy()
    print(f"  Filtering: {len(df)} → {len(filtered)} neighborhoods ({len(filtered)/len(df)*100:.1f}% passed)")
    return filtered.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create composite features that capture location desirability signals.
    """
    df = df.copy()

    # Diversity index (1 - Herfindahl index across ethnicities)
    ethnicity_cols = ["Asian_Pct", "White_Pct", "Hispanic_Pct", "Black_Pct", "Other_Ethnicity_Pct"]
    proportions = df[ethnicity_cols].div(100)
    df["Diversity_Index"] = 1 - (proportions ** 2).sum(axis=1)

    # Income-adjusted foot traffic
    df["Income_Traffic_Score"] = (
        df["Foot_Traffic_Score"] * (df["Median_HH_Income"] / df["Median_HH_Income"].median())
    )

    # Youth density score (18-34 + median age penalty for older areas)
    df["Youth_Score"] = df["Pct_Age_18_34"] / 100 - (df["Median_Age"] - 30).clip(lower=0) * 0.005

    # Accessibility composite
    df["Accessibility_Score"] = (df["Walk_Score"] + df["Transit_Score"]) / 200

    # Market penetration opportunity (high Asian community, low competitors)
    df["Market_Opportunity"] = (df["Asian_Pct"] / 100) * (1 - df["Competitor_Density"] / 20)

    # Overall site attractiveness score (0–100)
    df["Site_Score"] = (
        df["Asian_Pct"]           * 0.30
        + df["Foot_Traffic_Score"] * 100 * 0.20
        + df["Pct_Income_Above_75k"] * 0.15
        + df["Pct_Age_18_34"]      * 0.10
        + df["Accessibility_Score"] * 100 * 0.10
        + df["Diversity_Index"]    * 100 * 0.05
        - df["Competitor_Density"] * 1.5
    ).clip(0, 100)

    return df


def encode_and_scale(
    df: pd.DataFrame,
    feature_cols: list,
    label_col: str = "Profitable",
    fit_encoder: LabelEncoder = None,
    fit_scaler: StandardScaler = None,
) -> tuple:
    """
    One-hot encode Tapestry segments, label-encode target, standard-scale numerics.

    Returns
    -------
    (X, y, label_encoder, scaler, feature_names)
    """
    working = df[feature_cols + [label_col]].copy()

    # One-hot encode Tapestry
    if "Tapestry_Segment" in feature_cols:
        working = pd.get_dummies(working, columns=["Tapestry_Segment"], drop_first=False)

    y = working[label_col].values
    X_raw = working.drop(columns=[label_col])
    feature_names = X_raw.columns.tolist()

    # Scale
    if fit_scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)
    else:
        scaler = fit_scaler
        X = scaler.transform(X_raw)

    return X, y, scaler, feature_names


FEATURE_COLS = [
    "Tapestry_Segment",
    "Asian_Pct", "White_Pct", "Hispanic_Pct", "Black_Pct",
    "Median_HH_Income", "Pct_Income_Above_75k", "Pct_Income_Below_30k",
    "Median_Age", "Pct_Age_18_34", "Pct_Age_35_54", "Pct_Age_55_Plus",
    "Pct_Female", "Pct_Male",
    "Population_Density", "Foot_Traffic_Score", "Competitor_Density",
    "Avg_Rent_Per_Sqft", "Walk_Score", "Transit_Score",
    "Diversity_Index", "Income_Traffic_Score", "Youth_Score",
    "Accessibility_Score", "Market_Opportunity", "Site_Score",
]


if __name__ == "__main__":
    from data_generation import generate_dataset
    df = generate_dataset()
    df = engineer_features(df)
    filtered = apply_filters(df)
    print(filtered[["Neighborhood_ID", "City", "Tapestry_Segment", "Site_Score", "Profitable"]].head(10))
