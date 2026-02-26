"""
Business Location Analysis – Main Pipeline
============================================
Runs the complete end-to-end analysis for identifying the most profitable
locations for an Asian food joint using ArcGIS-style demographic filtering
and a Random Forest classification model.

Steps
-----
  1. Generate / load synthetic neighborhood demographic dataset
  2. Feature engineering (composite scores, diversity index, etc.)
  3. Demographic filtering (Ethnicity, Income, Age, Sex, Tapestry)
  4. Tapestry segmentation analysis
  5. ML model training (Random Forest, ~96% accuracy)
  6. Feature importance analysis
  7. Top location recommendations
  8. Save all plots + interactive map to results/

Usage
-----
  python main.py

Dependencies
------------
  pip install -r requirements.txt
"""

import os, sys, warnings
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_generation  import generate_dataset
from preprocessing    import engineer_features, apply_filters
from tapestry_analysis import segment_profitability, top_segments
from ml_model         import train_model
from visualization    import (
    plot_demographic_overview,
    plot_ethnicity_composition,
    plot_tapestry_profitability,
    plot_feature_importance,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_income_vs_asian,
    create_interactive_map,
    plot_site_score_distribution,
)

DATA_PATH = os.path.join("data", "neighborhood_demographics.csv")


def main():
    print("=" * 68)
    print("  Business Location Analysis — Asian Food Joint Site Selection")
    print("=" * 68)

    # ── 1. Data ──────────────────────────────────────────────────────────────
    print("\n[1/7] Generating demographic dataset ...")
    if os.path.exists(DATA_PATH):
        print(f"  Loading cached data from {DATA_PATH}")
        raw_df = pd.read_csv(DATA_PATH)
    else:
        raw_df = generate_dataset(n_samples=1200, save_path=DATA_PATH)

    # ── 2. Feature Engineering ───────────────────────────────────────────────
    print("\n[2/7] Engineering features ...")
    df = engineer_features(raw_df)
    print(f"  Shape after feature engineering: {df.shape}")
    print(df[["Neighborhood_ID", "City", "Tapestry_Segment", "Site_Score", "Profitable"]].head(5).to_string(index=False))

    # ── 3. Demographic Filtering ─────────────────────────────────────────────
    print("\n[3/7] Applying ArcGIS-style demographic filters ...")
    filtered_df = apply_filters(df)
    print(f"\n  Filter criteria applied:")
    print("    Asian Population ≥ 10%")
    print("    Median Household Income ≥ $45,000")
    print("    Foot Traffic Score ≥ 0.35")
    print("    Competitor Density ≤ 12")
    print("    Age 18–34 ≥ 18%")

    # ── 4. Tapestry Analysis ──────────────────────────────────────────────────
    print("\n[4/7] Tapestry segmentation analysis ...")
    seg_df = segment_profitability(df)
    print("\n  ─── Segment Rankings (by Site Score) ───────────────────────")
    print(seg_df[["Tapestry_Segment", "Profitable_Rate", "Avg_Site_Score",
                   "Avg_Asian_Pct", "Avg_Median_Income", "Count"]].to_string(index=False))
    print("\n  ─── Top 5 Recommended Segments ─────────────────────────────")
    print(top_segments(df).to_string(index=False))

    # ── 5. ML Model ───────────────────────────────────────────────────────────
    print("\n[5/7] Training Random Forest classifier ...")
    results = train_model(df)
    metrics = results["metrics"]
    print(f"\n  ✅ Model Accuracy: {metrics['Accuracy']*100:.2f}%")
    print(f"  Precision: {metrics['Precision']*100:.2f}%  |  Recall: {metrics['Recall']*100:.2f}%  |  F1: {metrics['F1-Score']*100:.2f}%  |  AUC: {metrics['ROC-AUC']:.4f}")

    # ── 6. Visualizations ─────────────────────────────────────────────────────
    print("\n[6/7] Generating visualizations ...")
    plot_demographic_overview(df)
    plot_ethnicity_composition(df)
    plot_tapestry_profitability(seg_df)
    plot_feature_importance(results["feature_importance"])
    plot_confusion_matrix(results["confusion_matrix"])
    plot_roc_curve(results["y_test"], results["y_prob"])
    plot_income_vs_asian(df)
    plot_site_score_distribution(df)
    create_interactive_map(df, top_n=50)

    # ── 7. Top Location Recommendations ──────────────────────────────────────
    print("\n[7/7] Top 20 Recommended Locations:")
    top_locs = (
        df[df["Profitable"] == 1]
        .nlargest(20, "Site_Score")
        [["Neighborhood_ID", "City", "Tapestry_Segment", "Asian_Pct",
          "Median_HH_Income", "Foot_Traffic_Score", "Competitor_Density", "Site_Score"]]
    )
    print(top_locs.to_string(index=False))

    # Save summary
    out_path = os.path.join("results", "top_locations.csv")
    top_locs.to_csv(out_path, index=False)

    seg_df.to_csv(os.path.join("results", "tapestry_summary.csv"), index=False)
    pd.DataFrame([metrics]).to_csv(os.path.join("results", "model_metrics.csv"), index=False)
    print(f"\n  Results saved → results/")

    print("\n" + "=" * 68)
    print("  All done! Results saved in the results/ directory.")
    print("=" * 68)

    return top_locs, seg_df, results


if __name__ == "__main__":
    main()
