"""Programmatic detection of the seven data problems in train.csv."""
import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from solar.data import load_params, load_raw, clean_roof_type


def check_leaking_column(train_df, holdout_df, target="energy_kwh"):
    """Check if any feature column is missing from holdout or leaks the target."""
    train_cols = set(train_df.columns) - {target}
    holdout_cols = set(holdout_df.columns)
    missing_from_holdout = sorted(train_cols - holdout_cols)
    return {
        "present": len(missing_from_holdout) > 0,
        "column": missing_from_holdout[0] if missing_from_holdout else None,
    }


def check_unit_mixup(train_df, group_col="area", threshold_ratio=5.0):
    """Check if one group recorded a numeric column in a different unit."""
    numeric_cols = [
        "panel_area_m2", "sunshine_hours", "temp_c",
        "dust_days", "panel_age_yr", "cloud_cover_pct",
    ]
    for col in numeric_cols:
        medians = train_df.groupby(group_col)[col].median()
        overall_med = medians.median()
        for grp, med in medians.items():
            if overall_med > 0 and med / overall_med >= threshold_ratio:
                factor = round(med / overall_med)
                # Snap to standard unit conversion factors
                for std_factor in [10, 12, 60, 100, 1000]:
                    if abs(factor - std_factor) / std_factor < 0.25:
                        factor = std_factor
                        break
                return {
                    "present": True,
                    "column": col,
                    "group_value": grp,
                    "factor": int(factor),
                }
    return {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel_value(train_df, later_df):
    """Check if any numeric column has an impossible repeated sentinel value."""
    numeric_cols = [
        "panel_area_m2", "sunshine_hours", "temp_c",
        "dust_days", "panel_age_yr", "cloud_cover_pct",
    ]
    candidates = [-999, -999.0, -1, -1.0, 999, 999.0, 9999, 9999.0]
    for col in numeric_cols:
        later_max = later_df[col].max()
        later_min = later_df[col].min()
        vc = train_df[col].value_counts()
        for val in candidates:
            if val in vc.index and (val > later_max * 2 or val < later_min):
                count = int(vc[val])
                if count >= 5:
                    return {
                        "present": True,
                        "column": col,
                        "value": int(val) if float(val).is_integer() else float(val),
                        "count": count,
                    }
    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicate_rows(train_df):
    """Count exact duplicate rows."""
    dup_count = int(train_df.duplicated().sum())
    return {"present": dup_count > 0, "count": dup_count}


def check_stuck_sensor(train_df, min_days=5):
    """Check if any sensor stayed constant for a long run of days."""
    numeric_cols = [
        "panel_area_m2", "sunshine_hours", "temp_c",
        "dust_days", "panel_age_yr", "cloud_cover_pct",
    ]
    df_sorted = train_df.sort_values("date")
    for col in numeric_cols:
        daily_nunique = df_sorted.groupby("date")[col].nunique()
        daily_val = df_sorted.groupby("date")[col].first()
        dates = list(daily_nunique.index)
        run_start = None
        run_val = None
        run_days = 0
        for dt in dates:
            if daily_nunique[dt] == 1:
                val = daily_val[dt]
                if val == run_val:
                    run_days += 1
                else:
                    run_start = dt
                    run_val = val
                    run_days = 1
                if run_days >= min_days:
                    return {
                        "present": True,
                        "column": col,
                        "start_date": run_start,
                        "end_date": dt,
                    }
            else:
                run_start = None
                run_val = None
                run_days = 0
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(train_df, later_df, target="energy_kwh"):
    """Check for target values typed 10x too large."""
    normal_max = later_df[target].max()
    typos = train_df[train_df[target] > normal_max * 2.5]
    return {
        "present": len(typos) > 0,
        "count": int(len(typos)) if len(typos) > 0 else None,
    }


def check_spelling_variants(train_df, later_df):
    """Check text columns for dirty spelling variants compared to later.csv."""
    for col in ["roof_type", "area"]:
        train_vals = set(train_df[col].dropna().unique())
        later_vals = set(later_df[col].dropna().unique())
        if len(train_vals) > len(later_vals):
            return {
                "present": True,
                "column": col,
                "true_levels": int(len(later_vals)),
            }
    return {"present": False, "column": None, "true_levels": None}


def find_all_issues(params=None):
    """Run all seven data checks and print a structured report."""
    if params is None:
        params = load_params()

    train_df = load_raw(params["data"]["raw_train"])
    later_df = load_raw(params["data"]["raw_later"])
    holdout_df = load_raw(params["data"]["holdout"])

    issues = {
        "leaking_column": check_leaking_column(train_df, holdout_df),
        "unit_mixup": check_unit_mixup(train_df),
        "sentinel_value": check_sentinel_value(train_df, later_df),
        "duplicate_rows": check_duplicate_rows(train_df),
        "stuck_sensor": check_stuck_sensor(train_df),
        "target_typos": check_target_typos(train_df, later_df),
        "spelling_variants": check_spelling_variants(train_df, later_df),
    }

    print("=== Seven Data Quality Checks ===")
    for name, res in issues.items():
        print(f"  {name}: {res}")
    return issues


if __name__ == "__main__":
    find_all_issues()
