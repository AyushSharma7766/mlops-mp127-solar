"""Tests for data loading and cleaning."""
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from solar.data import clean_train, clean_roof_type


def _make_sample(overrides=None):
    """Build a minimal one-row DataFrame for testing."""
    row = {
        "record_id": "R0001",
        "date": "2026-01-01",
        "panel_area_m2": 25.0,
        "sunshine_hours": 6.0,
        "temp_c": 32.0,
        "dust_days": 10,
        "panel_age_yr": 5.0,
        "cloud_cover_pct": 40,
        "roof_type": "flat",
        "area": "Old City",
        "energy_kwh": 28.0,
    }
    if overrides:
        row.update(overrides)
    return pd.DataFrame([row])


def test_clean_removes_duplicates():
    """Duplicate rows are dropped, keeping one copy."""
    df = pd.concat([_make_sample(), _make_sample()], ignore_index=True)
    result = clean_train(df)
    assert len(result) == 1


def test_clean_fixes_spelling_variants():
    """Dirty roof_type values are normalised to flat / sloped / tin."""
    df = pd.concat([
        _make_sample({"roof_type": " TIN."}),
        _make_sample({"record_id": "R0002", "roof_type": "SLOPED"}),
        _make_sample({"record_id": "R0003", "roof_type": "fla."}),
    ], ignore_index=True)
    result = clean_train(df)
    assert set(result["roof_type"].unique()) == {"tin", "sloped", "flat"}


def test_clean_fixes_unit_mixup():
    """New Colony sunshine_hours are divided by 60."""
    df = _make_sample({"area": "New Colony", "sunshine_hours": 360.0})
    result = clean_train(df)
    assert abs(result["sunshine_hours"].iloc[0] - 6.0) < 0.01


def test_clean_replaces_sentinel():
    """panel_age_yr == 999 is replaced with the median."""
    df = pd.concat([
        _make_sample({"panel_age_yr": 999.0}),
        _make_sample({"record_id": "R0002", "panel_age_yr": 4.0}),
        _make_sample({"record_id": "R0003", "panel_age_yr": 8.0}),
    ], ignore_index=True)
    result = clean_train(df)
    assert 999.0 not in result["panel_age_yr"].values


def test_clean_fixes_target_typo():
    """energy_kwh > 100 is divided by 10."""
    df = _make_sample({"energy_kwh": 300.0})
    result = clean_train(df)
    assert abs(result["energy_kwh"].iloc[0] - 30.0) < 0.01
