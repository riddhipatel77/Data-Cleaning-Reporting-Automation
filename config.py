"""
config.py — Central configuration for paths, email, and settings.
Edit this file before running any script.
"""

import os

# ── Base Paths ─────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))

DATA_RAW     = os.path.join(BASE_DIR, "data", "raw")
DATA_CLEANED = os.path.join(BASE_DIR, "data", "cleaned")
REPORTS_DIR  = os.path.join(BASE_DIR, "reports")
TEMPLATES_DIR= os.path.join(BASE_DIR, "templates")
NOTEBOOKS_DIR= os.path.join(BASE_DIR, "notebooks")
SCRIPTS_DIR  = os.path.join(BASE_DIR, "scripts")

# ── File Names ─────────────────────────────────────────────────────────────
RAW_FILE         = os.path.join(DATA_RAW,     "sales_raw.csv")
CLEANED_FILE     = os.path.join(DATA_CLEANED, "sales_cleaned.csv")
CLEANING_LOG     = os.path.join(DATA_CLEANED, "cleaning_log.csv")
EXCEL_REPORT     = os.path.join(REPORTS_DIR,  "sales_report.xlsx")
HTML_REPORT      = os.path.join(REPORTS_DIR,  "sales_report.html")
PDF_REPORT       = os.path.join(REPORTS_DIR,  "sales_report.pdf")

# ── Email Settings (fill in before Phase 5) ───────────────────────────────
EMAIL_SENDER   = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"        # Use Gmail App Password
EMAIL_RECEIVER = "receiver@example.com"
SMTP_HOST      = "smtp.gmail.com"
SMTP_PORT      = 587

# ── Cleaning Thresholds ────────────────────────────────────────────────────
OUTLIER_METHOD      = "IQR"    # "IQR" or "zscore"
ZSCORE_THRESHOLD    = 3.0
IQR_MULTIPLIER      = 1.5
NULL_DROP_THRESHOLD = 0.6      # Drop column if >60 % null

# ── Create all dirs on import ─────────────────────────────────────────────
for _dir in [DATA_RAW, DATA_CLEANED, REPORTS_DIR, TEMPLATES_DIR,
             NOTEBOOKS_DIR, SCRIPTS_DIR]:
    os.makedirs(_dir, exist_ok=True)