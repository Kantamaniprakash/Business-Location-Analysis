"""
Visualization Module
=====================
All static (matplotlib/seaborn) and interactive (folium) plots for the
Business Location Analysis project.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc

sns.set_theme(style="darkgrid", palette="muted")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(SAVE_DIR, exist_ok=True)

PROFITABLE_COLOR     = "#2ecc71"
NOT_PROFITABLE_COLOR = "#e74c3c"
ACCENT               = "#3498db"


def _save(fig, name: str):
    path = os.path.join(SAVE_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close(fig)


# ── 1. Demographic Overview ───────────────────────────────────────────────────

def plot_demographic_overview(df: pd.DataFrame, save: bool = True):
    """Distribution of key demographic variables split by profitability."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    features = [
        ("Asian_Pct",         "Asian Population (%)"),
        ("Median_HH_Income",  "Median HH Income ($)"),
        ("Pct_Age_18_34",     "Age 18–34 (%)"),
        ("Foot_Traffic_Score","Foot Traffic Score"),
        ("Competitor_Density","Competitor Density"),
        ("Walk_Score",        "Walk Score"),
    ]

    for ax, (col, label) in zip(axes, features):
        for val, color, lbl in [(0, NOT_PROFITABLE_COLOR, "Not Profitable"),
                                 (1, PROFITABLE_COLOR,     "Profitable")]:
            subset = df[df["Profitable"] == val][col]
            subset.plot.hist(ax=ax, bins=30, alpha=0.55, color=color, label=lbl, density=True)
            subset.plot.kde(ax=ax, color=color, linewidth=1.8)
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Density")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Demographic Distributions by Location Profitability", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if save:
        _save(fig, "01_demographic_overview.png")
    return fig


# ── 2. Ethnicity Composition ──────────────────────────────────────────────────

def plot_ethnicity_composition(df: pd.DataFrame, save: bool = True):
    """Stacked bar chart of average ethnicity composition per Tapestry segment."""
    eth_cols = ["Asian_Pct", "White_Pct", "Hispanic_Pct", "Black_Pct", "Other_Ethnicity_Pct"]
    seg_eth  = df.groupby("Tapestry_Segment")[eth_cols].mean()
    seg_eth  = seg_eth.loc[seg_eth["Asian_Pct"].sort_values(ascending=False).index]

    colors = ["#e74c3c", "#3498db", "#f39c12", "#2ecc71", "#9b59b6"]
    fig, ax = plt.subplots(figsize=(12, 6))
    seg_eth.plot(kind="barh", stacked=True, color=colors, ax=ax, width=0.7)
    ax.set_title("Average Ethnicity Composition by Tapestry Segment (%)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Average Percentage (%)")
    ax.set_ylabel("Tapestry Segment")
    ax.legend(["Asian", "White", "Hispanic", "Black", "Other"], loc="lower right")
    fig.tight_layout()
    if save:
        _save(fig, "02_ethnicity_composition.png")
    return fig


# ── 3. Tapestry Segment Profitability ─────────────────────────────────────────

def plot_tapestry_profitability(seg_df: pd.DataFrame, save: bool = True):
    """Horizontal bar chart of profitability rate per segment."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Profitability rate
    seg_sorted = seg_df.sort_values("Profitable_Rate")
    colors = [PROFITABLE_COLOR if r >= 55 else NOT_PROFITABLE_COLOR
              for r in seg_sorted["Profitable_Rate"]]
    axes[0].barh(seg_sorted["Tapestry_Segment"], seg_sorted["Profitable_Rate"],
                 color=colors, edgecolor="white", linewidth=0.5)
    axes[0].axvline(55, color="grey", linestyle="--", linewidth=1.2, label="55% threshold")
    axes[0].set_xlabel("Profitability Rate (%)")
    axes[0].set_title("Profitability Rate by Tapestry Segment", fontsize=12, fontweight="bold")
    axes[0].legend()

    # Average site score
    seg_sorted2 = seg_df.sort_values("Avg_Site_Score")
    cmap_vals   = seg_sorted2["Avg_Site_Score"] / seg_sorted2["Avg_Site_Score"].max()
    axes[1].barh(
        seg_sorted2["Tapestry_Segment"], seg_sorted2["Avg_Site_Score"],
        color=plt.cm.RdYlGn(cmap_vals), edgecolor="white", linewidth=0.5
    )
    axes[1].set_xlabel("Average Site Attractiveness Score (0–100)")
    axes[1].set_title("Average Site Score by Tapestry Segment", fontsize=12, fontweight="bold")

    fig.suptitle("Tapestry Segmentation Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if save:
        _save(fig, "03_tapestry_profitability.png")
    return fig


# ── 4. Feature Importance ─────────────────────────────────────────────────────

def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 20, save: bool = True):
    """Horizontal bar chart of top-N Random Forest feature importances."""
    top = fi_df.head(top_n).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top["Feature"], top["Importance"], color=ACCENT, edgecolor="white")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_title(f"Top {top_n} Feature Importances – Random Forest", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gini Importance")
    fig.tight_layout()
    if save:
        _save(fig, "04_feature_importance.png")
    return fig


# ── 5. Confusion Matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, save: bool = True):
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Not Profitable", "Profitable"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix – Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if save:
        _save(fig, "05_confusion_matrix.png")
    return fig


# ── 6. ROC Curve ─────────────────────────────────────────────────────────────

def plot_roc_curve(y_test: np.ndarray, y_prob: np.ndarray, save: bool = True):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc_val = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color=ACCENT, linewidth=2, label=f"ROC Curve (AUC = {roc_auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.10, color=ACCENT)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve – Profitability Classifier", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save:
        _save(fig, "06_roc_curve.png")
    return fig


# ── 7. Income vs Asian % scatter ─────────────────────────────────────────────

def plot_income_vs_asian(df: pd.DataFrame, save: bool = True):
    fig, ax = plt.subplots(figsize=(10, 6))
    for val, color, lbl in [(0, NOT_PROFITABLE_COLOR, "Not Profitable"),
                             (1, PROFITABLE_COLOR,     "Profitable")]:
        sub = df[df["Profitable"] == val]
        ax.scatter(sub["Asian_Pct"], sub["Median_HH_Income"] / 1000,
                   c=color, alpha=0.45, s=20, label=lbl)
    ax.set_xlabel("Asian Population (%)")
    ax.set_ylabel("Median Household Income ($000s)")
    ax.set_title("Asian Population % vs. Median Income\nby Location Profitability",
                 fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    if save:
        _save(fig, "07_income_vs_asian_pct.png")
    return fig


# ── 8. Site Score Map (Folium) ────────────────────────────────────────────────

def create_interactive_map(df: pd.DataFrame, top_n: int = 50, save: bool = True):
    """
    Create a Folium choropleth-style interactive map with marker clusters
    for the top-N recommended locations.
    """
    try:
        import folium
        from folium.plugins import MarkerCluster
    except ImportError:
        print("  folium not installed — skipping interactive map")
        return None

    center = [df["Latitude"].mean(), df["Longitude"].mean()]
    m = folium.Map(location=center, zoom_start=5, tiles="CartoDB positron")

    # All neighborhoods (light markers)
    for _, row in df.iterrows():
        color  = PROFITABLE_COLOR if row["Profitable"] == 1 else NOT_PROFITABLE_COLOR
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=4,
            color=color,
            fill=True,
            fill_opacity=0.5,
            popup=folium.Popup(
                f"<b>{row['Neighborhood_ID']}</b><br>"
                f"City: {row['City']}<br>"
                f"Segment: {row['Tapestry_Segment']}<br>"
                f"Asian %: {row['Asian_Pct']:.1f}%<br>"
                f"Income: ${row['Median_HH_Income']:,}<br>"
                f"Site Score: {row['Site_Score']:.1f}<br>"
                f"Profitable: {'✅ Yes' if row['Profitable'] == 1 else '❌ No'}",
                max_width=250,
            ),
        ).add_to(m)

    # Top-N recommended locations (star markers)
    top_locs = df[df["Profitable"] == 1].nlargest(top_n, "Site_Score")
    cluster  = MarkerCluster(name="Top Recommended Locations").add_to(m)
    for _, row in top_locs.iterrows():
        folium.Marker(
            location=[row["Latitude"], row["Longitude"]],
            icon=folium.Icon(color="green", icon="star"),
            popup=folium.Popup(
                f"<b>⭐ RECOMMENDED</b><br>"
                f"<b>{row['Neighborhood_ID']}</b><br>"
                f"City: {row['City']}<br>"
                f"Segment: {row['Tapestry_Segment']}<br>"
                f"Asian %: {row['Asian_Pct']:.1f}%<br>"
                f"Income: ${row['Median_HH_Income']:,}<br>"
                f"Site Score: {row['Site_Score']:.1f}",
                max_width=250,
            ),
        ).add_to(cluster)

    # Legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index:1000;
                background-color:white; padding:12px; border-radius:8px;
                border:2px solid grey; font-size:13px;">
      <b>Location Profitability</b><br>
      <span style="color:#2ecc71;">●</span> Profitable<br>
      <span style="color:#e74c3c;">●</span> Not Profitable<br>
      <span style="color:#2ecc71;">★</span> Top Recommended
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl().add_to(m)

    if save:
        path = os.path.join(SAVE_DIR, "08_interactive_map.html")
        m.save(path)
        print(f"  Saved → {path}")

    return m


# ── 9. Site Score Distribution ────────────────────────────────────────────────

def plot_site_score_distribution(df: pd.DataFrame, save: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # KDE by profitability
    for val, color, lbl in [(0, NOT_PROFITABLE_COLOR, "Not Profitable"),
                             (1, PROFITABLE_COLOR,     "Profitable")]:
        sub = df[df["Profitable"] == val]["Site_Score"]
        sub.plot.hist(ax=axes[0], bins=40, alpha=0.55, color=color, label=lbl, density=True)
        sub.plot.kde(ax=axes[0], color=color, linewidth=2)
    axes[0].set_title("Site Score Distribution by Profitability", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Site Attractiveness Score (0–100)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # Box plot per tapestry segment
    seg_order = df.groupby("Tapestry_Segment")["Site_Score"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, y="Tapestry_Segment", x="Site_Score",
                order=seg_order, palette="RdYlGn", orient="h", ax=axes[1])
    axes[1].set_title("Site Score Distribution by Tapestry Segment", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Site Attractiveness Score (0–100)")
    axes[1].set_ylabel("")

    fig.suptitle("Site Attractiveness Score Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if save:
        _save(fig, "09_site_score_distribution.png")
    return fig
