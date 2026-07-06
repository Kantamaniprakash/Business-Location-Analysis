"""
Smoke tests for the Business Location Analysis project.

These tests are intentionally lightweight: they verify that the source
modules are present and syntactically valid, and (when the scientific
stack is installed) that the core preprocessing filters behave correctly.
No network access or API keys are required.
"""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SRC_MODULES = [
    "src/__init__.py",
    "src/data_generation.py",
    "src/preprocessing.py",
    "src/tapestry_analysis.py",
    "src/ml_model.py",
    "src/visualization.py",
]


def test_key_files_exist():
    for rel in ["README.md", "requirements.txt", "main.py", *SRC_MODULES]:
        assert (ROOT / rel).is_file(), f"missing expected file: {rel}"


@pytest.mark.parametrize("rel", SRC_MODULES + ["main.py"])
def test_source_files_parse(rel):
    source = (ROOT / rel).read_text(encoding="utf-8")
    ast.parse(source, filename=rel)


def test_preprocessing_imports():
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from src import preprocessing

    assert callable(preprocessing.apply_filters)
    assert callable(preprocessing.engineer_features)
    assert "min_asian_pct" in preprocessing.DEFAULT_FILTERS


def test_apply_filters_shortlists_only_qualifying_rows():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from src.preprocessing import apply_filters

    df = pd.DataFrame(
        {
            "Neighborhood_ID": ["pass", "low_income", "low_asian", "crowded"],
            "Asian_Pct": [25.0, 25.0, 5.0, 25.0],
            "Median_HH_Income": [80_000, 30_000, 80_000, 80_000],
            "Foot_Traffic_Score": [0.8, 0.8, 0.8, 0.8],
            "Competitor_Density": [3, 3, 3, 20],
            "Pct_Age_18_34": [30.0, 30.0, 30.0, 30.0],
        }
    )

    filtered = apply_filters(df)

    assert list(filtered["Neighborhood_ID"]) == ["pass"]


def test_apply_filters_respects_overrides():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from src.preprocessing import apply_filters

    df = pd.DataFrame(
        {
            "Asian_Pct": [8.0],
            "Median_HH_Income": [50_000],
            "Foot_Traffic_Score": [0.5],
            "Competitor_Density": [5],
            "Pct_Age_18_34": [20.0],
        }
    )

    # 8% Asian population fails the default 10% threshold ...
    assert apply_filters(df).empty
    # ... but passes when the threshold is relaxed via overrides.
    assert len(apply_filters(df, {"min_asian_pct": 5.0})) == 1


def test_engineer_features_adds_composite_columns():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from src.preprocessing import engineer_features

    df = pd.DataFrame(
        {
            "Asian_Pct": [30.0, 12.0],
            "White_Pct": [40.0, 55.0],
            "Hispanic_Pct": [15.0, 18.0],
            "Black_Pct": [10.0, 10.0],
            "Other_Ethnicity_Pct": [5.0, 5.0],
            "Median_HH_Income": [85_000, 52_000],
            "Pct_Income_Above_75k": [45.0, 22.0],
            "Median_Age": [32.0, 41.0],
            "Pct_Age_18_34": [34.0, 21.0],
            "Foot_Traffic_Score": [0.75, 0.4],
            "Competitor_Density": [4, 9],
            "Walk_Score": [88, 55],
            "Transit_Score": [80, 40],
        }
    )

    out = engineer_features(df)

    for col in [
        "Diversity_Index",
        "Income_Traffic_Score",
        "Youth_Score",
        "Accessibility_Score",
        "Market_Opportunity",
        "Site_Score",
    ]:
        assert col in out.columns, f"missing engineered feature: {col}"

    assert out["Site_Score"].between(0, 100).all()
    assert out["Diversity_Index"].between(0, 1).all()
    # Input frame must not be mutated.
    assert "Site_Score" not in df.columns
