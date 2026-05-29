"""
scripts/reporter.py — Generate a styled HTML (+ optional PDF) report
                       and optionally email it.

Run:  python scripts/reporter.py
Input:  data/cleaned/sales_cleaned.csv
        data/cleaned/cleaning_log.csv
        templates/report_template.html
Output: reports/sales_report.html
        reports/sales_report.pdf  (if weasyprint is installed)
"""

import sys, os, base64, io, smtplib, logging
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from jinja2 import Environment, FileSystemLoader

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="Blues_d")


# ── Data loaders ───────────────────────────────────────────────────────────

def load_cleaned() -> pd.DataFrame:
    if not os.path.exists(config.CLEANED_FILE):
        raise FileNotFoundError(
            f"Cleaned file not found: {config.CLEANED_FILE}\n"
            "Run scripts/cleaner.py first."
        )
    return pd.read_csv(config.CLEANED_FILE, low_memory=False)


def load_log() -> pd.DataFrame | None:
    if os.path.exists(config.CLEANING_LOG):
        return pd.read_csv(config.CLEANING_LOG)
    return None


# ── Chart helpers ──────────────────────────────────────────────────────────

def fig_to_b64(fig) -> str:
    """Render a matplotlib figure to a base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64


def chart_null_heatmap(df: pd.DataFrame) -> tuple[str, str, str]:
    """Heatmap of null values per column."""
    fig, ax = plt.subplots(figsize=(9, 3))
    null_pct = (df.isnull().mean() * 100).sort_values(ascending=False)
    null_pct = null_pct[null_pct > 0]
    if null_pct.empty:
        null_pct = pd.Series([0], index=["(no nulls)"])
    sns.barplot(x=null_pct.index, y=null_pct.values, ax=ax, color="#2f5496")
    ax.set_title("Null % per Column (after cleaning)")
    ax.set_xlabel("")
    ax.set_ylabel("Null %")
    ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    return "Null Heatmap", fig_to_b64(fig), "Percentage of null values remaining per column."


def chart_numeric_distributions(df: pd.DataFrame) -> tuple[str, str, str]:
    """Histograms for up to 4 numeric columns."""
    num_cols = df.select_dtypes(include=[np.number]).columns[:4].tolist()
    if not num_cols:
        return None
    n = len(num_cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, num_cols):
        ax.hist(df[col].dropna(), bins=30, color="#2f5496", edgecolor="#ffffff", alpha=.85)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    fig.suptitle("Numeric Column Distributions", fontweight="bold")
    fig.tight_layout()
    return "Distributions", fig_to_b64(fig), "Distribution of key numeric columns after cleaning."


def chart_category_counts(df: pd.DataFrame) -> tuple[str, str, str] | None:
    """Bar chart for the first categorical column."""
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if not cat_cols:
        return None
    col = cat_cols[0]
    counts = df[col].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.barplot(y=counts.index, x=counts.values, ax=ax, palette="Blues_d")
    ax.set_title(f"Top values — {col}")
    ax.set_xlabel("Count")
    ax.set_ylabel("")
    fig.tight_layout()
    return f"Category: {col}", fig_to_b64(fig), f"Value counts for '{col}'."


def chart_trend_over_time(df: pd.DataFrame) -> tuple[str, str, str] | None:
    """Line chart if there's a datetime and numeric column."""
    dt_cols  = df.select_dtypes(include=["datetime64[ns]"]).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not dt_cols or not num_cols:
        return None
    dt_col  = dt_cols[0]
    val_col = num_cols[0]
    trend = df.set_index(dt_col)[val_col].resample("M").sum().reset_index()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(trend[dt_col], trend[val_col], color="#2f5496", linewidth=2, marker="o")
    ax.fill_between(trend[dt_col], trend[val_col], alpha=.15, color="#2f5496")
    ax.set_title(f"Monthly trend — {val_col}")
    ax.set_xlabel("")
    ax.set_ylabel(val_col)
    fig.tight_layout()
    return f"Trend: {val_col}", fig_to_b64(fig), f"Monthly trend of '{val_col}' over time."


def build_charts(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    builders = [
        chart_null_heatmap,
        chart_numeric_distributions,
        chart_category_counts,
        chart_trend_over_time,
    ]
    charts = []
    for fn in builders:
        try:
            result = fn(df)
            if result:
                charts.append(result)
        except Exception as e:
            log.warning(f"Chart skipped ({fn.__name__}): {e}")
    return charts


# ── Quality score ──────────────────────────────────────────────────────────

def compute_quality(df: pd.DataFrame, log_df: pd.DataFrame | None) -> tuple[int, list]:
    completeness = round(100 - df.isnull().mean().mean() * 100, 1)
    uniqueness   = round(100 - df.duplicated().mean() * 100, 1)
    # Consistency: % of numeric cols where std > 0 (non-constant)
    num_cols = df.select_dtypes(include=[np.number]).columns
    consistency = round(
        (df[num_cols].std() > 0).mean() * 100 if len(num_cols) else 100.0, 1
    )
    overall = round((completeness + uniqueness + consistency) / 3, 1)
    metrics = [
        ("Completeness (non-null %)", completeness),
        ("Uniqueness (no duplicate rows)", uniqueness),
        ("Consistency (non-constant columns)", consistency),
    ]
    return int(overall), metrics


# ── HTML render ────────────────────────────────────────────────────────────

def render_html(df: pd.DataFrame, log_df: pd.DataFrame | None) -> str:
    charts  = build_charts(df)
    quality_score, quality_metrics = compute_quality(df, log_df)

    last = log_df.tail(1) if log_df is not None else None

    def safe(key, default=0):
        try:
            return int(last[key].values[0]) if last is not None and key in last.columns else default
        except Exception:
            return default

    context = {
        "run_date":      datetime.now().strftime("%d %b %Y, %H:%M"),
        "dataset_name":  os.path.basename(config.CLEANED_FILE),
        "after_rows":    f"{len(df):,}",
        "after_cols":    len(df.columns),
        "nulls_filled":  f"{safe('nulls_filled'):,}",
        "dupes_removed": f"{safe('before_dupes') - safe('after_dupes'):,}",
        "outliers_capped": f"{safe('outliers_capped'):,}",
        "quality_score": quality_score,
        "quality_metrics": quality_metrics,
        "charts":        charts,
        "log_cols":      list(log_df.columns) if log_df is not None else [],
        "log_rows":      [list(r) for r in log_df.itertuples(index=False)] if log_df is not None else [],
    }

    env      = Environment(loader=FileSystemLoader(config.TEMPLATES_DIR))
    template = env.get_template("report_template.html")
    return template.render(**context)


# ── Save outputs ───────────────────────────────────────────────────────────

def save_html(html: str) -> None:
    with open(config.HTML_REPORT, "w", encoding="utf-8") as f:
        f.write(html)
    log.info(f"HTML report saved → {config.HTML_REPORT}")


def save_pdf(html: str) -> None:
    try:
        from weasyprint import HTML as WP
        WP(string=html, base_url=config.REPORTS_DIR).write_pdf(config.PDF_REPORT)
        log.info(f"PDF  report saved → {config.PDF_REPORT}")
    except ImportError:
        log.warning("weasyprint not installed — skipping PDF. "
                    "Run: pip install weasyprint")
    except Exception as e:
        log.warning(f"PDF generation failed: {e}")


# ── Email ──────────────────────────────────────────────────────────────────

def send_email_report() -> None:
    if not os.path.exists(config.PDF_REPORT):
        log.warning("PDF not found — attaching HTML report instead.")
        attach_path = config.HTML_REPORT
        attach_name = "sales_report.html"
        mime_type   = "text/html"
    else:
        attach_path = config.PDF_REPORT
        attach_name = "sales_report.pdf"
        mime_type   = "application/pdf"

    msg = MIMEMultipart()
    msg["Subject"] = f"📊 Automated Data Report — {datetime.now().strftime('%d %b %Y')}"
    msg["From"]    = config.EMAIL_SENDER
    msg["To"]      = config.EMAIL_RECEIVER
    msg.attach(MIMEText(
        "Hi,\n\nPlease find the automated data cleaning & analysis report attached.\n\n"
        "This report was generated automatically by the data pipeline.\n\n"
        "Best regards,\nData Pipeline Bot",
        "plain"
    ))

    with open(attach_path, "rb") as f:
        part = MIMEBase("application", "octet-stream")
        part.set_payload(f.read())
    encoders.encode_base64(part)
    part.add_header("Content-Disposition", f"attachment; filename={attach_name}")
    msg.attach(part)

    try:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT) as server:
            server.starttls()
            server.login(config.EMAIL_SENDER, config.EMAIL_PASSWORD)
            server.sendmail(config.EMAIL_SENDER, config.EMAIL_RECEIVER, msg.as_string())
        log.info(f"Email sent → {config.EMAIL_RECEIVER}")
    except Exception as e:
        log.error(f"Email failed: {e}\nCheck EMAIL_SENDER / EMAIL_PASSWORD in config.py")


# ── Main ───────────────────────────────────────────────────────────────────

def build_report(send_email: bool = False) -> None:
    log.info("═" * 55)
    log.info("REPORT GENERATOR — START")
    log.info("═" * 55)

    df     = load_cleaned()
    log_df = load_log()

    html = render_html(df, log_df)
    save_html(html)
    save_pdf(html)

    if send_email:
        send_email_report()

    log.info("═" * 55)
    log.info("REPORT GENERATOR — COMPLETE")
    log.info("═" * 55)


if __name__ == "__main__":
    # Pass --email flag to also send the email
    send = "--email" in sys.argv
    build_report(send_email=send)