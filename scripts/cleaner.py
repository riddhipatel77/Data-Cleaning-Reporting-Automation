"""
scripts/cleaner.py — Core data cleaning engine.

Run:  python scripts/cleaner.py
Input:  data/raw/sales_raw.csv
Output: data/cleaned/sales_cleaned.csv
        data/cleaned/cleaning_log.csv
"""

import re
import sys
import os
import logging
import pandas as pd
import numpy as np
from datetime import datetime

# ── allow "python scripts/cleaner.py" from project root ───────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ── Logging setup ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler()]
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ══════════════════════════════════════════════════════════════════════════

def load_data(path: str) -> pd.DataFrame:
    """Load CSV and return a DataFrame. Raises FileNotFoundError with a hint."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw file not found at:\n  {path}\n"
            "Download a dataset (e.g. Kaggle Superstore Sales) and save it there."
        )
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    log.info(f"Loaded  {df.shape[0]:,} rows × {df.shape[1]} columns from {path}")
    return df


# ══════════════════════════════════════════════════════════════════════════
# 2. AUDIT  (returns a stats dict for the log)
# ══════════════════════════════════════════════════════════════════════════

def audit(df: pd.DataFrame, label: str = "before") -> dict:
    stats = {
        f"{label}_rows":   len(df),
        f"{label}_cols":   len(df.columns),
        f"{label}_nulls":  int(df.isnull().sum().sum()),
        f"{label}_dupes":  int(df.duplicated().sum()),
    }
    log.info(f"[{label}]  rows={stats[f'{label}_rows']:,}  "
             f"nulls={stats[f'{label}_nulls']:,}  "
             f"dupes={stats[f'{label}_dupes']:,}")
    return stats


# ══════════════════════════════════════════════════════════════════════════
# 3. COLUMN-LEVEL NULLS — drop columns that are mostly empty
# ══════════════════════════════════════════════════════════════════════════

def drop_high_null_columns(df: pd.DataFrame,
                           threshold: float = config.NULL_DROP_THRESHOLD) -> pd.DataFrame:
    null_frac = df.isnull().mean()
    to_drop   = null_frac[null_frac > threshold].index.tolist()
    if to_drop:
        df = df.drop(columns=to_drop)
        log.info(f"Dropped {len(to_drop)} high-null column(s): {to_drop}")
    return df


# ══════════════════════════════════════════════════════════════════════════
# 4. DUPLICATE REMOVAL
# ══════════════════════════════════════════════════════════════════════════

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        log.info(f"Removed {dropped:,} exact duplicate row(s).")
    return df


# ══════════════════════════════════════════════════════════════════════════
# 5. DATA-TYPE FIXING
# ══════════════════════════════════════════════════════════════════════════

def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Auto-detect and fix:
      • Columns with 'date' in their name  → datetime
      • Object columns that are really numeric → float/int
    """
    for col in df.columns:
        # Date columns
        if "date" in col.lower() or "time" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col], infer_format=True, errors="coerce")
                log.info(f"  Converted '{col}' → datetime")
            except Exception:
                pass
            continue

        # Numeric columns stored as strings
        if df[col].dtype == object:
            converted = pd.to_numeric(
                df[col].astype(str).str.replace(r"[\$,£€%]", "", regex=True).str.strip(),
                errors="coerce"
            )
            # Only swap if we successfully parsed ≥80 % of non-null values
            non_null = df[col].notna().sum()
            parsed   = converted.notna().sum()
            if non_null > 0 and (parsed / non_null) >= 0.80:
                df[col] = converted
                log.info(f"  Converted '{col}' → numeric")

    return df


# ══════════════════════════════════════════════════════════════════════════
# 6. STRING STANDARDISATION
# ══════════════════════════════════════════════════════════════════════════

def standardise_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, title-case text columns, clean phone numbers."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)   # collapse inner spaces
        )
        # Title-case if it looks like a name/category (not emails/IDs)
        if not any(k in col.lower() for k in ["id", "email", "url", "code", "zip"]):
            df[col] = df[col].str.title()

        # Clean phone numbers — keep digits and + only
        if "phone" in col.lower() or "tel" in col.lower():
            df[col] = df[col].apply(
                lambda x: re.sub(r"[^\d+]", "", str(x)) if pd.notna(x) else x
            )

    return df


# ══════════════════════════════════════════════════════════════════════════
# 7. MISSING VALUE IMPUTATION
# ══════════════════════════════════════════════════════════════════════════

def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    • Numeric  → median imputation
    • Datetime → forward-fill, then backward-fill
    • Object   → mode imputation; if no mode, fill 'Unknown'
    • Drop rows where critical-looking columns (id, key, date) are null
    Returns (cleaned_df, total_nulls_filled).
    """
    filled = 0

    # Drop rows missing critical columns
    critical_patterns = ["id", "key", "order", "date", "time"]
    for col in df.columns:
        if any(p in col.lower() for p in critical_patterns):
            before = df[col].isna().sum()
            if before:
                df = df.dropna(subset=[col])
                log.info(f"  Dropped {before} rows with null in critical column '{col}'")

    # Numeric
    for col in df.select_dtypes(include=[np.number]).columns:
        n = df[col].isna().sum()
        if n:
            df[col] = df[col].fillna(df[col].median())
            filled += n
            log.info(f"  Filled {n} nulls in '{col}' with median ({df[col].median():.2f})")

    # Datetime
    for col in df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        n = df[col].isna().sum()
        if n:
            df[col] = df[col].ffill().bfill()
            filled += n
            log.info(f"  Forward/backward-filled {n} nulls in datetime '{col}'")

    # Categorical / object
    for col in df.select_dtypes(include="object").columns:
        n = df[col].isna().sum()
        if n:
            mode_vals = df[col].mode()
            fill_val  = mode_vals[0] if len(mode_vals) else "Unknown"
            df[col] = df[col].fillna(fill_val)
            filled  += n
            log.info(f"  Filled {n} nulls in '{col}' with '{fill_val}'")

    return df, filled


# ══════════════════════════════════════════════════════════════════════════
# 8. OUTLIER DETECTION & CAPPING
# ══════════════════════════════════════════════════════════════════════════

def handle_outliers(df: pd.DataFrame,
                    method: str = config.OUTLIER_METHOD) -> tuple[pd.DataFrame, int]:
    """
    Flag outliers using IQR or Z-score, then cap them (Winsorize).
    Returns (df, total_outliers_capped).
    """
    total_capped = 0
    num_cols = df.select_dtypes(include=[np.number]).columns

    for col in num_cols:
        series = df[col].dropna()
        if method == "IQR":
            Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
            IQR    = Q3 - Q1
            lo, hi = Q1 - config.IQR_MULTIPLIER * IQR, Q3 + config.IQR_MULTIPLIER * IQR
        else:  # zscore
            mean, std = series.mean(), series.std()
            lo = mean - config.ZSCORE_THRESHOLD * std
            hi = mean + config.ZSCORE_THRESHOLD * std

        mask = (df[col] < lo) | (df[col] > hi)
        n    = mask.sum()
        if n:
            df[col]      = df[col].clip(lower=lo, upper=hi)
            total_capped += n
            log.info(f"  Capped {n} outlier(s) in '{col}' [{lo:.2f} – {hi:.2f}]")

    return df, total_capped


# ══════════════════════════════════════════════════════════════════════════
# 9. SAVE OUTPUTS
# ══════════════════════════════════════════════════════════════════════════

def save_cleaned(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
    log.info(f"Cleaned data saved → {path}  ({len(df):,} rows)")


def save_log(stats: dict, path: str) -> None:
    stats["run_timestamp"] = datetime.now().isoformat(timespec="seconds")
    log_df = pd.DataFrame([stats])

    if os.path.exists(path):
        existing = pd.read_csv(path)
        log_df   = pd.concat([existing, log_df], ignore_index=True)

    log_df.to_csv(path, index=False)
    log.info(f"Cleaning log saved  → {path}")


# ══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════

def run_cleaning_pipeline() -> pd.DataFrame:
    log.info("═" * 55)
    log.info("DATA CLEANING PIPELINE — START")
    log.info("═" * 55)

    df = load_data(config.RAW_FILE)

    stats_before = audit(df, "before")

    df = drop_high_null_columns(df)
    df = remove_duplicates(df)
    df = fix_data_types(df)
    df = standardise_strings(df)
    df, nulls_filled = handle_missing_values(df)
    df, outliers_capped = handle_outliers(df)

    stats_after = audit(df, "after")

    save_cleaned(df, config.CLEANED_FILE)

    log_stats = {
        **stats_before,
        **stats_after,
        "nulls_filled":     nulls_filled,
        "outliers_capped":  outliers_capped,
    }
    save_log(log_stats, config.CLEANING_LOG)

    log.info("═" * 55)
    log.info("DATA CLEANING PIPELINE — COMPLETE")
    log.info("═" * 55)
    return df


if __name__ == "__main__":
    run_cleaning_pipeline()