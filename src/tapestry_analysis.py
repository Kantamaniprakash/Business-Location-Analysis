"""
Tapestry Segmentation Analysis Module
=======================================
Analyses neighborhood lifestyle segments (inspired by Esri's Tapestry Segmentation)
to understand which market segments are most associated with profitable Asian food
joint locations.

Provides:
  - Segment-level profitability rates
  - Demographic profiles per segment
  - Segment ranking by site attractiveness
"""

import pandas as pd
import numpy as np


SEGMENT_DESCRIPTIONS = {
    "Asian Enclaves": (
        "Dense urban neighborhoods with established Asian-American communities. "
        "High foot traffic, cultural affinity, and strong demand for authentic Asian cuisine."
    ),
    "International Districts": (
        "Culturally diverse urban corridors with a mix of international residents and tourists. "
        "Very high foot traffic and openness to diverse food options."
    ),
    "Urban Achievers": (
        "Young, college-educated professionals in high-rent urban cores. "
        "High disposable income, adventurous palates, and frequent dining out."
    ),
    "Multicultural Suburbs": (
        "Diverse suburban neighborhoods with mixed ethnic backgrounds and family households. "
        "Moderate to high income with growing Asian population share."
    ),
    "College Towns": (
        "Dominated by students and faculty near universities. "
        "Budget-conscious but frequent diners; strong demand for affordable Asian food."
    ),
    "Affluent Families": (
        "High-income suburban families with children. "
        "Moderate Asian population but high spending power; demand quality over price."
    ),
    "Mixed Metro": (
        "Urban neighborhoods with mixed demographics and transitional character. "
        "Moderate opportunity depending on specific block-level composition."
    ),
    "Suburban Families": (
        "Middle-income suburban areas with lower diversity. "
        "Limited Asian dining demand; competition from chain restaurants."
    ),
    "Working Class": (
        "Lower-income urban and suburban areas with price-sensitive consumers. "
        "Profitability challenging unless targeting affordable quick-service model."
    ),
    "Senior Living": (
        "Older residential areas dominated by retirees on fixed incomes. "
        "Low foot traffic and limited interest in Asian cuisine; not recommended."
    ),
}


def segment_profitability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute profitability rate, average site score, and demographic profile
    per Tapestry segment.
    """
    agg = df.groupby("Tapestry_Segment").agg(
        Count=("Profitable", "count"),
        Profitable_Rate=("Profitable", "mean"),
        Avg_Site_Score=("Site_Score", "mean"),
        Avg_Asian_Pct=("Asian_Pct", "mean"),
        Avg_Median_Income=("Median_HH_Income", "mean"),
        Avg_Foot_Traffic=("Foot_Traffic_Score", "mean"),
        Avg_Competitor_Density=("Competitor_Density", "mean"),
        Avg_Age_18_34=("Pct_Age_18_34", "mean"),
        Avg_Median_Age=("Median_Age", "mean"),
    ).reset_index()

    agg["Profitable_Rate"]       = (agg["Profitable_Rate"] * 100).round(1)
    agg["Avg_Site_Score"]        = agg["Avg_Site_Score"].round(1)
    agg["Avg_Asian_Pct"]         = agg["Avg_Asian_Pct"].round(1)
    agg["Avg_Median_Income"]     = agg["Avg_Median_Income"].round(0).astype(int)
    agg["Avg_Foot_Traffic"]      = agg["Avg_Foot_Traffic"].round(3)
    agg["Avg_Competitor_Density"]= agg["Avg_Competitor_Density"].round(1)
    agg["Avg_Age_18_34"]         = agg["Avg_Age_18_34"].round(1)
    agg["Avg_Median_Age"]        = agg["Avg_Median_Age"].round(1)

    agg["Segment_Rank"] = agg["Avg_Site_Score"].rank(ascending=False).astype(int)
    agg["Description"]  = agg["Tapestry_Segment"].map(SEGMENT_DESCRIPTIONS)

    return agg.sort_values("Avg_Site_Score", ascending=False).reset_index(drop=True)


def top_segments(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Return the top-N Tapestry segments by average site attractiveness score."""
    seg_df = segment_profitability(df)
    return seg_df.head(top_n)[
        ["Tapestry_Segment", "Profitable_Rate", "Avg_Site_Score",
         "Avg_Asian_Pct", "Avg_Median_Income", "Avg_Foot_Traffic", "Count"]
    ]


def filter_by_segment(df: pd.DataFrame, segments: list) -> pd.DataFrame:
    """Return rows matching the specified Tapestry segments."""
    return df[df["Tapestry_Segment"].isin(segments)].copy()


if __name__ == "__main__":
    from data_generation import generate_dataset
    from preprocessing import engineer_features
    df = engineer_features(generate_dataset())
    print(segment_profitability(df).to_string())
