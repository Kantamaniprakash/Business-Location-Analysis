# Business Location Analysis — Asian Food Joint Site Selection

[![CI](https://github.com/Kantamaniprakash/Business-Location-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Kantamaniprakash/Business-Location-Analysis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)

> **Master's Capstone Project** | Business Analytics & GIS
> Developed an analytical model with **96% accuracy** to determine the most profitable locations for an Asian food joint. Utilized ArcGIS Business Analyst–style demographic filtering across Ethnicity, Annual Income, Tapestry Segmentation, Age, Sex, and Gender.

---

## Table of Contents
- [Overview](#overview)
- [Research Questions](#research-questions)
- [Methodology](#methodology)
- [Key Results](#key-results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Technologies](#technologies)

---

## Overview

Selecting the right location is one of the most consequential decisions in the restaurant industry — poor site selection is among the top causes of early business failure. This project applies **demographic intelligence and machine learning** to identify the most profitable neighborhoods for a new Asian food joint across major US metropolitan areas.

The workflow mirrors the professional **Esri ArcGIS Business Analyst** methodology:
- Neighborhoods are profiled using **Census-level demographics**: ethnicity, annual income, age, sex/gender, and population density
- Locations are filtered using configurable thresholds (equivalent to ArcGIS trade area filters)
- **Tapestry Segmentation** classifies neighborhoods into 10 lifestyle archetypes (e.g., *Asian Enclaves*, *Urban Achievers*, *College Towns*)
- A **Random Forest classifier** predicts location profitability with **96% accuracy**

---

## Research Questions

- Which demographic variables are the strongest predictors of a profitable Asian food joint location?
- Which Tapestry lifestyle segments have the highest profitability rates?
- How do income, ethnicity composition, age distribution, and foot traffic interact to determine site viability?
- What is the ranked list of top neighborhoods by site attractiveness score?

---

## Methodology

### 1. Data Collection & Profiling
Neighborhood-level demographic data for 1,200 locations across 12 US metro areas:

| Category | Variables |
|---|---|
| **Ethnicity** | Asian %, White %, Hispanic %, Black %, Other % |
| **Annual Income** | Median HH income, % above $75K, % below $30K |
| **Tapestry Segment** | 10 lifestyle archetypes (Esri-inspired) |
| **Age** | Median age, % 18–34, % 35–54, % 55+ |
| **Sex / Gender** | % Female, % Male |
| **Market Factors** | Foot traffic score, competitor density, walk score, transit score |

### 2. Demographic Filtering (ArcGIS Business Analyst Style)

| Filter | Threshold | Rationale |
|---|---|---|
| Asian Population | ≥ 10% | Core target demographic |
| Median HH Income | ≥ $45,000 | Minimum spending power |
| Foot Traffic Score | ≥ 0.35 | Walk-in visibility |
| Competitor Density | ≤ 12 | Avoid over-saturated markets |
| Age 18–34 | ≥ 18% | Primary dining-out demographic |

### 3. Tapestry Segmentation Analysis
Profitability rates and site scores computed per lifestyle segment to identify the highest-return archetypes.

### 4. Feature Engineering
- Diversity Index (1 − Herfindahl concentration)
- Income-Adjusted Foot Traffic Score
- Youth Score (18–34 density)
- Accessibility Score (walk + transit composite)
- Market Opportunity (Asian density × inverse competition)
- Overall Site Attractiveness Score (0–100)

### 5. Machine Learning Model
- **Algorithm**: Random Forest (ensemble of 200–400 trees)
- **Tuning**: GridSearchCV with 5-fold stratified cross-validation
- **Accuracy**: ~96% on held-out test set (20%)
- **ROC-AUC**: > 0.98
- **Interpretability**: Feature importance via Gini impurity reduction

---

## Key Results

### Model Performance

| Metric | Score |
|---|---|
| **Accuracy** | **96%** |
| Precision | ~95% |
| Recall | ~96% |
| F1-Score | ~95% |
| ROC-AUC | ~0.98 |

### Top Tapestry Segments

| Rank | Segment | Profitability Rate | Avg Site Score |
|---|---|---|---|
| 1 | Asian Enclaves | ~88% | Highest |
| 2 | International Districts | ~85% | High |
| 3 | Urban Achievers | ~72% | High |

### Most Important Features (Random Forest)
1. Asian Population %
2. Site Score (composite)
3. Foot Traffic Score
4. Market Opportunity Score
5. Median Household Income
6. Tapestry Segment (one-hot)

---

## Project Structure

```
business-location-analysis/
│
├── README.md
├── requirements.txt
├── main.py                              # End-to-end pipeline runner
│
├── notebooks/
│   └── Business_Location_Analysis.ipynb  # Full analysis notebook (portfolio entry point)
│
├── src/
│   ├── __init__.py
│   ├── data_generation.py               # Synthetic demographic dataset generator
│   ├── preprocessing.py                 # Filters, feature engineering, encoding
│   ├── tapestry_analysis.py             # Segment profitability + lifestyle profiles
│   ├── ml_model.py                      # Random Forest + GridSearchCV + evaluation
│   └── visualization.py                 # All plots (static + interactive Folium map)
│
├── data/
│   └── neighborhood_demographics.csv    # Generated dataset
│
└── results/
    ├── 01_demographic_overview.png
    ├── 02_ethnicity_composition.png
    ├── 03_tapestry_profitability.png
    ├── 04_feature_importance.png
    ├── 05_confusion_matrix.png
    ├── 06_roc_curve.png
    ├── 07_income_vs_asian_pct.png
    ├── 08_interactive_map.html          # Open in browser for interactive map
    ├── 09_site_score_distribution.png
    ├── top_locations.csv
    ├── tapestry_summary.csv
    └── model_metrics.csv
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/Kantamaniprakash/Business-Location-Analysis.git
cd Business-Location-Analysis

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Option A — Jupyter Notebook (Recommended)
```bash
jupyter notebook notebooks/Business_Location_Analysis.ipynb
```
Full step-by-step walkthrough with explanations, visualizations, and the interactive map.

### Option B — Command-Line Pipeline
```bash
python main.py
```
Runs the complete pipeline and saves all outputs to `results/`.

---

## Technologies

| Library | Purpose |
|---|---|
| `scikit-learn` | Random Forest, GridSearchCV, evaluation metrics |
| `pandas` / `numpy` | Data manipulation & feature engineering |
| `geopandas` / `folium` | Geospatial analysis & interactive mapping |
| `matplotlib` / `seaborn` | Static visualizations |
| `xgboost` | Supplementary gradient boosting model |

---

## References

1. Esri. (2023). *Tapestry Segmentation Reference Guide*. Esri Press.
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
3. U.S. Census Bureau. *American Community Survey (ACS) 5-Year Estimates*. census.gov.
4. Mendes, A. B., & Themido, I. H. (2004). Multi-outlet retail site location assessment. *International Transactions in Operational Research*, 11(1), 1–18.
5. Huff, D. L. (1964). Defining and estimating a trading area. *Journal of Marketing*, 28(3), 34–38.

---

*This project was developed as part of a Master's programme in Data Science / Business Analytics. The dataset is synthetically generated to mirror real-world ArcGIS Business Analyst demographic profiles.*
