"""Data loading and cleaning for MP127 Rooftop Solar Energy."""
import pandas as pd
import numpy as np
import yaml
import hashlib


def load_params(path="params.yaml"):
    """Load parameters from params.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)


def compute_sha256(filepath):
    """Compute SHA-256 hash of a file."""
    return hashlib.sha256(open(filepath, "rb").read()).hexdigest()


def load_raw(filepath):
    """Load a raw CSV file."""
    return pd.read_csv(filepath)


def clean_roof_type(series):
    """Normalise roof_type spellings to flat / sloped / tin."""
    cleaned = series.str.strip().str.lower().str.rstrip(".")
    mapping = {}
    for val in cleaned.unique():
        if val.startswith("fla"):
            mapping[val] = "flat"
        elif val.startswith("slo"):
            mapping[val] = "sloped"
        elif val.startswith("tin"):
            mapping[val] = "tin"
        else:
            mapping[val] = val
    return cleaned.map(mapping)


def clean_train(df, params=None):
    """Apply all cleaning steps to train.csv.

    Steps:
        1. Remove exact duplicate rows
        2. Fix roof_type spelling variants -> flat, sloped, tin
        3. Fix unit mixup: New Colony sunshine_hours recorded in minutes (÷60)
        4. Replace sentinel 999 in panel_age_yr with median
        5. Fix target typos: energy_kwh > 100 are 10x too big (÷10)
    """
    if params is None:
        params = load_params()
    cp = params.get("cleaning", {})
    df = df.copy()

    # 1. Remove duplicate rows
    df = df.drop_duplicates()

    # 2. Fix spelling variants in roof_type
    df["roof_type"] = clean_roof_type(df["roof_type"])

    # 3. Fix unit mixup: New Colony sunshine_hours in minutes -> hours
    unit_group = cp.get("unit_mixup_group", "New Colony")
    factor = cp.get("unit_mixup_factor", 60)
    mask_unit = df["area"] == unit_group
    df.loc[mask_unit, "sunshine_hours"] = df.loc[mask_unit, "sunshine_hours"] / factor

    # 4. Replace sentinel value 999 in panel_age_yr with NaN then median
    sentinel_col = cp.get("sentinel_column", "panel_age_yr")
    sentinel_val = cp.get("sentinel_value", 999)
    df.loc[df[sentinel_col] == sentinel_val, sentinel_col] = np.nan
    median_val = df[sentinel_col].median()
    df[sentinel_col] = df[sentinel_col].fillna(median_val)

    # 5. Fix target typos: energy_kwh > threshold are 10x too big
    threshold = cp.get("target_typo_threshold", 100)
    divisor = cp.get("target_typo_divisor", 10)
    mask_typo = df["energy_kwh"] > threshold
    df.loc[mask_typo, "energy_kwh"] = df.loc[mask_typo, "energy_kwh"] / divisor

    return df


ROOF_CATEGORIES = ["flat", "sloped", "tin"]
AREA_CATEGORIES = ["Industrial", "New Colony", "Old City"]


def prepare_features(df, params=None):
    """One-hot encode categorical features consistently for train & inference."""
    if params is None:
        params = load_params()
    feature_cols = params["model"]["features"]
    out = df[feature_cols].copy()
    out["roof_type"] = pd.Categorical(out["roof_type"], categories=ROOF_CATEGORIES)
    out["area"] = pd.Categorical(out["area"], categories=AREA_CATEGORIES)
    out = pd.get_dummies(out, columns=["roof_type", "area"], drop_first=True, dtype=float)
    return out


def clean_inference(df, params=None):
    """Clean a dataframe for inference (no target column)."""
    if params is None:
        params = load_params()
    df = df.copy()
    df["roof_type"] = clean_roof_type(df["roof_type"])
    # holdout / later should already have correct units, but be safe
    return df
