"""
scripts/excel_report.py — Generate a styled multi-sheet Excel workbook.

Run:  python scripts/excel_report.py
Input:  data/cleaned/sales_cleaned.csv
        data/cleaned/cleaning_log.csv
Output: reports/sales_report.xlsx
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

import logging
import pandas as pd
import numpy as np
import xlsxwriter

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────

def load_cleaned() -> pd.DataFrame:
    if not os.path.exists(config.CLEANED_FILE):
        raise FileNotFoundError(
            f"Cleaned file not found: {config.CLEANED_FILE}\n"
            "Run scripts/cleaner.py first."
        )
    df = pd.read_csv(config.CLEANED_FILE, low_memory=False)
    log.info(f"Loaded cleaned data: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def col_widths(df: pd.DataFrame) -> list[int]:
    """Return per-column auto-widths (max of header vs data length, capped at 40)."""
    widths = []
    for col in df.columns:
        max_data = df[col].astype(str).str.len().max() if len(df) else 0
        widths.append(min(max(len(col), int(max_data)) + 2, 40))
    return widths


# ══════════════════════════════════════════════════════════════════════════
# SHEET 1 — Cleaned Data
# ══════════════════════════════════════════════════════════════════════════

def write_cleaned_sheet(workbook, df: pd.DataFrame) -> None:
    ws = workbook.add_worksheet("Cleaned Data")

    # Formats
    hdr_fmt = workbook.add_format({
        "bold": True, "font_color": "#FFFFFF",
        "bg_color": "#2F5496", "border": 1,
        "align": "center", "valign": "vcenter"
    })
    even_fmt = workbook.add_format({"bg_color": "#DCE6F1", "border": 1})
    odd_fmt  = workbook.add_format({"bg_color": "#FFFFFF",  "border": 1})
    num_fmt  = workbook.add_format({"num_format": "#,##0.00",
                                    "bg_color": "#FFFFFF", "border": 1})

    widths = col_widths(df)

    # Header row
    for c, col in enumerate(df.columns):
        ws.write(0, c, col, hdr_fmt)
        ws.set_column(c, c, widths[c])
    ws.set_row(0, 22)

    # Data rows
    for r, row in enumerate(df.itertuples(index=False), start=1):
        fmt = even_fmt if r % 2 == 0 else odd_fmt
        for c, val in enumerate(row):
            if isinstance(val, (int, float)) and not pd.isna(val):
                ws.write_number(r, c, val, num_fmt)
            else:
                ws.write(r, c, str(val) if not pd.isna(val) else "", fmt)

    # Freeze top row
    ws.freeze_panes(1, 0)
    # Auto-filter
    ws.autofilter(0, 0, len(df), len(df.columns) - 1)

    log.info(f"  Sheet 'Cleaned Data' written ({len(df):,} rows)")


# ══════════════════════════════════════════════════════════════════════════
# SHEET 2 — Cleaning Summary
# ══════════════════════════════════════════════════════════════════════════

def write_summary_sheet(workbook) -> None:
    ws = workbook.add_worksheet("Cleaning Summary")

    if not os.path.exists(config.CLEANING_LOG):
        ws.write(0, 0, "Run cleaner.py first to generate the log.")
        return

    log_df = pd.read_csv(config.CLEANING_LOG).tail(1)  # most recent run

    title_fmt = workbook.add_format({
        "bold": True, "font_size": 14,
        "font_color": "#2F5496", "bottom": 2
    })
    label_fmt = workbook.add_format({"bold": True, "bg_color": "#F2F2F2", "border": 1})
    val_fmt   = workbook.add_format({"num_format": "#,##0", "border": 1})
    good_fmt  = workbook.add_format({"font_color": "#375623", "bg_color": "#E2EFDA",
                                     "bold": True, "border": 1})

    ws.merge_range("A1:B1", "Data Cleaning — Run Summary", title_fmt)
    ws.set_column("A:A", 28)
    ws.set_column("B:B", 18)

    fields = [
        ("Before: Rows",         "before_rows"),
        ("Before: Nulls",        "before_nulls"),
        ("Before: Duplicates",   "before_dupes"),
        ("After: Rows",          "after_rows"),
        ("After: Nulls",         "after_nulls"),
        ("After: Duplicates",    "after_dupes"),
        ("Nulls Filled",         "nulls_filled"),
        ("Outliers Capped",      "outliers_capped"),
        ("Run Timestamp",        "run_timestamp"),
    ]

    for i, (label, key) in enumerate(fields, start=2):
        ws.write(i, 0, label, label_fmt)
        val = log_df[key].values[0] if key in log_df.columns else "N/A"
        fmt = good_fmt if label.startswith("After") else val_fmt
        ws.write(i, 1, val, fmt)

    log.info("  Sheet 'Cleaning Summary' written")


# ══════════════════════════════════════════════════════════════════════════
# SHEET 3 — Pivot Analysis
# ══════════════════════════════════════════════════════════════════════════

def write_pivot_sheet(workbook, df: pd.DataFrame) -> None:
    ws = workbook.add_worksheet("Pivot Analysis")

    # Detect category and numeric columns automatically
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not cat_cols or not num_cols:
        ws.write(0, 0, "Not enough columns for a pivot.")
        return

    group_col  = cat_cols[0]
    value_col  = num_cols[0]

    pivot = (
        df.groupby(group_col)[value_col]
        .agg(["sum", "mean", "count"])
        .rename(columns={"sum": "Total", "mean": "Average", "count": "Count"})
        .reset_index()
        .sort_values("Total", ascending=False)
    )

    hdr_fmt = workbook.add_format({
        "bold": True, "bg_color": "#375623",
        "font_color": "#FFFFFF", "border": 1, "align": "center"
    })
    num_fmt = workbook.add_format({"num_format": "#,##0.00", "border": 1})
    row_fmt = workbook.add_format({"border": 1})

    ws.merge_range("A1:D1",
                   f"Pivot: {value_col} by {group_col}",
                   workbook.add_format({"bold": True, "font_size": 13,
                                         "font_color": "#375623"}))
    for c, col in enumerate(pivot.columns):
        ws.write(1, c, col, hdr_fmt)
        ws.set_column(c, c, 20)

    for r, row in enumerate(pivot.itertuples(index=False), start=2):
        for c, val in enumerate(row):
            if isinstance(val, (int, float)):
                ws.write_number(r, c, val, num_fmt)
            else:
                ws.write(r, c, str(val), row_fmt)

    # ── Embedded bar chart ────────────────────────────────────────────────
    chart = workbook.add_chart({"type": "bar"})
    n = len(pivot)
    chart.add_series({
        "name":       f"Total {value_col}",
        "categories": ["Pivot Analysis", 2, 0, 1 + n, 0],
        "values":     ["Pivot Analysis", 2, 1, 1 + n, 1],
        "fill":       {"color": "#375623"},
    })
    chart.set_title({"name": f"{value_col} by {group_col}"})
    chart.set_legend({"none": True})
    chart.set_size({"width": 480, "height": 280})
    ws.insert_chart(f"F3", chart)

    log.info(f"  Sheet 'Pivot Analysis' written (grouped by '{group_col}')")


# ══════════════════════════════════════════════════════════════════════════
# SHEET 4 — Conditional Formatting example
# ══════════════════════════════════════════════════════════════════════════

def write_conditional_sheet(workbook, df: pd.DataFrame) -> None:
    ws   = workbook.add_worksheet("Flagged Outliers")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not num_cols:
        ws.write(0, 0, "No numeric columns to flag.")
        return

    target_col = num_cols[0]
    sub = df[[target_col]].copy()
    threshold = sub[target_col].quantile(0.25)   # bottom quartile = "low"

    hdr_fmt = workbook.add_format({
        "bold": True, "bg_color": "#C00000",
        "font_color": "#FFFFFF", "border": 1
    })
    ws.write(0, 0, target_col, hdr_fmt)
    ws.set_column(0, 0, 20)

    for r, val in enumerate(sub[target_col], start=1):
        ws.write_number(r, 0, val)

    # Red background for values below threshold
    ws.conditional_format(1, 0, len(sub), 0, {
        "type":     "cell",
        "criteria": "less than",
        "value":    threshold,
        "format":   workbook.add_format({"bg_color": "#FFC7CE", "font_color": "#9C0006"})
    })
    # Green for top-quartile
    ws.conditional_format(1, 0, len(sub), 0, {
        "type":     "cell",
        "criteria": "greater than",
        "value":    sub[target_col].quantile(0.75),
        "format":   workbook.add_format({"bg_color": "#C6EFCE", "font_color": "#276221"})
    })

    log.info(f"  Sheet 'Flagged Outliers' written (column: '{target_col}')")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def build_excel_report() -> None:
    log.info("═" * 55)
    log.info("EXCEL REPORT — START")
    log.info("═" * 55)

    df = load_cleaned()

    workbook = xlsxwriter.Workbook(config.EXCEL_REPORT)

    write_cleaned_sheet(workbook, df)
    write_summary_sheet(workbook)
    write_pivot_sheet(workbook, df)
    write_conditional_sheet(workbook, df)

    workbook.close()
    log.info(f"Excel report saved → {config.EXCEL_REPORT}")
    log.info("═" * 55)
    log.info("EXCEL REPORT — COMPLETE")
    log.info("═" * 55)


if __name__ == "__main__":
    build_excel_report()