"""Tests for model training utilities."""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from solar.data import prepare_features


def test_prepare_features_creates_dummies():
    """prepare_features one-hot encodes roof_type and area."""
    df = pd.DataFrame({
        "panel_area_m2": [25.0, 30.0],
        "sunshine_hours": [6.0, 8.0],
        "temp_c": [32.0, 34.0],
        "dust_days": [10, 5],
        "panel_age_yr": [5.0, 3.0],
        "cloud_cover_pct": [40, 50],
        "roof_type": ["flat", "tin"],
        "area": ["Old City", "Industrial"],
    })
    result = prepare_features(df)
    # Should have more columns than original due to dummies
    assert len(result.columns) > 6
    # Original categorical columns should be gone
    assert "roof_type" not in result.columns
    assert "area" not in result.columns
