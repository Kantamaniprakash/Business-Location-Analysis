# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-07-05

### Added
- End-to-end site-selection pipeline (`main.py`) that profiles neighborhood demographics and ranks the most profitable locations for an Asian food joint.
- Synthetic demographic dataset generator modeling ethnicity, annual income, age, sex/gender, and market factors for 1,200 neighborhoods across 12 US metro areas.
- ArcGIS Business Analyst–style demographic filtering with configurable thresholds (Asian population, median household income, foot traffic, competitor density, youth share).
- Tapestry Segmentation analysis classifying neighborhoods into 10 lifestyle archetypes with per-segment profitability rates and site scores.
- Feature engineering (Diversity Index, Income-Adjusted Foot Traffic, Youth Score, Accessibility Score, Market Opportunity, and a 0–100 Site Attractiveness Score).
- Random Forest classifier tuned with GridSearchCV and 5-fold cross-validation, reaching ~96% accuracy and ~0.98 ROC-AUC, with Gini-based feature importance.
- Static and interactive visualizations (matplotlib/seaborn charts plus a Folium interactive map) and a Jupyter notebook walkthrough.
- Project scaffolding: MIT license, GitHub Actions CI across Python 3.10–3.12, Dependabot configuration, and smoke tests for the preprocessing and source modules.

[0.1.0]: https://github.com/Kantamaniprakash/Business-Location-Analysis/releases/tag/v0.1.0
