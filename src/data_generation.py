"""
Demographic Data Generation Module
====================================
Generates a realistic synthetic dataset of US neighborhood / ZIP-code level
demographic profiles used to evaluate potential locations for an Asian food joint.

Features mirror the variables available in Esri Business Analyst / ArcGIS:
  - Ethnicity composition (%)
  - Annual household income distribution
  - Tapestry Segmentation lifestyle group
  - Age distribution
  - Sex / Gender breakdown
  - Geographic coordinates (lat/lon)
  - Foot-traffic proxy score
  - Competitor density

The 'Profitable' target label is derived from a rule-based formula that mirrors
real-world site-selection logic, ensuring the ML model can learn meaningful patterns.
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42

# ── Tapestry-style lifestyle segments (inspired by Esri Tapestry Segmentation) ──
TAPESTRY_SEGMENTS = {
    "Asian Enclaves":        {"asian_bias": 0.60, "income_center": 62_000,  "age_center": 35, "profitable_base": 0.88},
    "International Districts":{"asian_bias": 0.50, "income_center": 55_000, "age_center": 32, "profitable_base": 0.85},
    "Urban Achievers":       {"asian_bias": 0.20, "income_center": 88_000,  "age_center": 30, "profitable_base": 0.72},
    "Multicultural Suburbs": {"asian_bias": 0.22, "income_center": 74_000,  "age_center": 37, "profitable_base": 0.68},
    "College Towns":         {"asian_bias": 0.15, "income_center": 38_000,  "age_center": 22, "profitable_base": 0.65},
    "Affluent Families":     {"asian_bias": 0.12, "income_center": 130_000, "age_center": 42, "profitable_base": 0.55},
    "Mixed Metro":           {"asian_bias": 0.18, "income_center": 60_000,  "age_center": 34, "profitable_base": 0.50},
    "Suburban Families":     {"asian_bias": 0.08, "income_center": 72_000,  "age_center": 40, "profitable_base": 0.40},
    "Working Class":         {"asian_bias": 0.06, "income_center": 42_000,  "age_center": 38, "profitable_base": 0.25},
    "Senior Living":         {"asian_bias": 0.05, "income_center": 48_000,  "age_center": 67, "profitable_base": 0.18},
}

# Major US metro areas with known high Asian-American populations
METRO_AREAS = [
    {"city": "San Francisco, CA",  "lat": 37.7749, "lon": -122.4194, "asian_multiplier": 1.8},
    {"city": "Los Angeles, CA",    "lat": 34.0522, "lon": -118.2437, "asian_multiplier": 1.6},
    {"city": "New York, NY",       "lat": 40.7128, "lon": -74.0060,  "asian_multiplier": 1.5},
    {"city": "Seattle, WA",        "lat": 47.6062, "lon": -122.3321, "asian_multiplier": 1.7},
    {"city": "Houston, TX",        "lat": 29.7604, "lon": -95.3698,  "asian_multiplier": 1.3},
    {"city": "Chicago, IL",        "lat": 41.8781, "lon": -87.6298,  "asian_multiplier": 1.2},
    {"city": "San Jose, CA",       "lat": 37.3382, "lon": -121.8863, "asian_multiplier": 2.0},
    {"city": "Washington, DC",     "lat": 38.9072, "lon": -77.0369,  "asian_multiplier": 1.4},
    {"city": "Boston, MA",         "lat": 42.3601, "lon": -71.0589,  "asian_multiplier": 1.3},
    {"city": "Dallas, TX",         "lat": 32.7767, "lon": -96.7970,  "asian_multiplier": 1.1},
    {"city": "Atlanta, GA",        "lat": 33.7490, "lon": -84.3880,  "asian_multiplier": 1.1},
    {"city": "Phoenix, AZ",        "lat": 33.4484, "lon": -112.0740, "asian_multiplier": 1.0},
]


def generate_dataset(n_samples: int = 1200, random_seed: int = RANDOM_SEED, save_path: str = None) -> pd.DataFrame:
    """
    Generate synthetic neighborhood demographic data.

    Parameters
    ----------
    n_samples   : int   number of neighborhoods to generate
    random_seed : int
    save_path   : str   optional CSV output path

    Returns
    -------
    pd.DataFrame  with demographic features and 'Profitable' label
    """
    rng = np.random.default_rng(random_seed)
    records = []

    tapestry_names = list(TAPESTRY_SEGMENTS.keys())
    segment_probs  = [0.10, 0.08, 0.12, 0.12, 0.10, 0.10, 0.10, 0.12, 0.08, 0.08]

    for i in range(n_samples):
        metro  = METRO_AREAS[i % len(METRO_AREAS)]
        seg_name = rng.choice(tapestry_names, p=segment_probs)
        seg  = TAPESTRY_SEGMENTS[seg_name]

        # ── Geography ───────────────────────────────────────────────────────
        lat = metro["lat"] + rng.normal(0, 0.18)
        lon = metro["lon"] + rng.normal(0, 0.18)

        # ── Ethnicity (%) ────────────────────────────────────────────────────
        asian_pct   = np.clip(
            rng.normal(seg["asian_bias"] * metro["asian_multiplier"], 0.12), 0.01, 0.95
        )
        white_pct   = np.clip(rng.normal(0.55 - asian_pct * 0.4, 0.15), 0.02, 0.90)
        hispanic_pct= np.clip(rng.normal(0.18, 0.10), 0.01, 0.55)
        black_pct   = np.clip(rng.normal(0.13, 0.10), 0.01, 0.55)
        other_pct   = np.clip(1.0 - asian_pct - white_pct - hispanic_pct - black_pct, 0.01, 0.20)
        total        = asian_pct + white_pct + hispanic_pct + black_pct + other_pct
        asian_pct, white_pct, hispanic_pct, black_pct, other_pct = (
            asian_pct/total, white_pct/total, hispanic_pct/total, black_pct/total, other_pct/total
        )

        # ── Income ───────────────────────────────────────────────────────────
        median_income = int(np.clip(rng.normal(seg["income_center"], 18_000), 22_000, 220_000))
        pct_above_75k = float(np.clip((median_income - 30_000) / 160_000 + rng.normal(0, 0.05), 0.05, 0.90))
        pct_below_30k = float(np.clip(0.5 - pct_above_75k * 0.5 + rng.normal(0, 0.05), 0.05, 0.60))

        # ── Age ──────────────────────────────────────────────────────────────
        median_age      = int(np.clip(rng.normal(seg["age_center"], 7), 18, 75))
        pct_18_34       = float(np.clip(rng.normal(0.27 + (35 - median_age) * 0.008, 0.05), 0.08, 0.55))
        pct_35_54       = float(np.clip(rng.normal(0.32, 0.06), 0.10, 0.50))
        pct_55_plus     = float(np.clip(1.0 - pct_18_34 - pct_35_54, 0.05, 0.55))

        # ── Sex / Gender ──────────────────────────────────────────────────────
        pct_female      = float(np.clip(rng.normal(0.513, 0.025), 0.45, 0.58))
        pct_male        = 1.0 - pct_female

        # ── Market Variables ──────────────────────────────────────────────────
        population_density = int(np.clip(rng.lognormal(8.5, 1.0), 500, 80_000))
        foot_traffic_score = float(np.clip(
            rng.normal(0.4 + asian_pct * 0.4 + pct_18_34 * 0.3 + np.log(population_density) / 30, 0.08),
            0.0, 1.0
        ))
        competitor_density = int(np.clip(rng.poisson(2 + asian_pct * 8), 0, 20))
        avg_rent_sqft      = float(np.clip(rng.normal(25 + median_income / 5000, 8), 8, 95))
        walk_score         = int(np.clip(rng.normal(50 + population_density / 2000, 15), 0, 100))
        transit_score      = int(np.clip(rng.normal(45 + population_density / 2500, 20), 0, 100))

        # ── Target Label (Profitable) ─────────────────────────────────────────
        score = (
            seg["profitable_base"]
            + asian_pct     * 0.40
            + pct_above_75k * 0.15
            + foot_traffic_score * 0.20
            + pct_18_34     * 0.10
            - competitor_density * 0.015
            + rng.normal(0, 0.04)
        )
        profitable = int(score > 0.62)

        records.append({
            "Neighborhood_ID":     f"NBH-{i+1:04d}",
            "City":                metro["city"],
            "Latitude":            round(lat, 6),
            "Longitude":           round(lon, 6),
            "Tapestry_Segment":    seg_name,
            # Ethnicity
            "Asian_Pct":           round(asian_pct * 100, 2),
            "White_Pct":           round(white_pct * 100, 2),
            "Hispanic_Pct":        round(hispanic_pct * 100, 2),
            "Black_Pct":           round(black_pct * 100, 2),
            "Other_Ethnicity_Pct": round(other_pct * 100, 2),
            # Income
            "Median_HH_Income":    median_income,
            "Pct_Income_Above_75k":round(pct_above_75k * 100, 2),
            "Pct_Income_Below_30k":round(pct_below_30k * 100, 2),
            # Age
            "Median_Age":          median_age,
            "Pct_Age_18_34":       round(pct_18_34 * 100, 2),
            "Pct_Age_35_54":       round(pct_35_54 * 100, 2),
            "Pct_Age_55_Plus":     round(pct_55_plus * 100, 2),
            # Sex / Gender
            "Pct_Female":          round(pct_female * 100, 2),
            "Pct_Male":            round(pct_male * 100, 2),
            # Market
            "Population_Density":  population_density,
            "Foot_Traffic_Score":  round(foot_traffic_score, 4),
            "Competitor_Density":  competitor_density,
            "Avg_Rent_Per_Sqft":   round(avg_rent_sqft, 2),
            "Walk_Score":          walk_score,
            "Transit_Score":       transit_score,
            # Target
            "Profitable":          profitable,
        })

    df = pd.DataFrame(records)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"  Dataset saved → {save_path}")

    pos = df["Profitable"].sum()
    print(f"  Generated {len(df)} neighborhoods  |  Profitable: {pos} ({pos/len(df)*100:.1f}%)")
    return df


if __name__ == "__main__":
    df = generate_dataset(save_path="../data/neighborhood_demographics.csv")
    print(df.head())
