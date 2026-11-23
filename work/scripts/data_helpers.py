"""Load cached 30-day page summaries and build the five review signals.

Search Console reports a page only on days when it has impressions. The
main study partitions include tracked zero days with gsc_data_available = FALSE and zero
metrics. So a day without Search Console data counts as zero impressions when
its row stores zeros and the client's tracking is active, meaning at least one
of the client's pages has data that day. Otherwise the day stays missing.
"""
from pathlib import Path
import os

import duckdb
import numpy as np
import pandas as pd

KEYS = ["client_hash_id", "content_hash_id"]
FEATURES = ["impressions_feature_30d", "clicks_feature_30d",
            "ctr_feature_30d_pct", "weighted_position_feature_30d", "momentum_pct"]
LABEL = "is_declining_label"
WINDOW_DAYS = 30
WINDOWS = [
    ("2025-10-02", "2025-10-31"), ("2025-11-01", "2025-11-30"),
    ("2025-11-02", "2025-12-01"), ("2025-12-02", "2025-12-31"),
    ("2026-01-01", "2026-01-30"), ("2025-12-31", "2026-01-29"),
    ("2026-01-30", "2026-02-28"), ("2026-01-31", "2026-03-01"),
    ("2026-03-02", "2026-03-31"), ("2026-04-01", "2026-04-30"),
    ("2026-04-02", "2026-05-01"), ("2026-05-02", "2026-05-31"),
    ("2026-06-01", "2026-06-30"),
]
CACHE = Path("work/outputs/cache/page_windows_v2")
COUNTS = ["source_rows", "source_duplicate_rows", "conflicting_gsc_days", "gsc_days",
          "zero_impression_days", "untracked_days", "blank_days", "missing_gsc_rows",
          "zero_filled_rows_with_values"]
TOTALS = ["impressions", "clicks", "position_sum", "early15", "late15"]


def summarize_month(connection, source):
    """One row per page and window from one monthly partition.

    Matching repeated rows count once. A day with conflicting repeats stays missing.
    """
    windows = ", ".join(f"('{start}_{end}', DATE '{start}', DATE '{end}')"
                        for start, end in WINDOWS)
    return connection.sql(f"""
        WITH daily AS (
            SELECT client_hash_id, content_hash_id, report_date,
                COUNT(*) AS source_rows,
                COUNT(DISTINCT struct_pack(available := gsc_data_available,
                    impressions := gsc_impressions, clicks := gsc_clicks,
                    position_sum := gsc_sum_position)) AS versions,
                BOOL_AND(gsc_data_available IS TRUE) AS has_gsc,
                MAX(gsc_impressions) AS impressions, MAX(gsc_clicks) AS clicks,
                MAX(gsc_sum_position) AS position_sum
            FROM read_parquet(?)
            GROUP BY client_hash_id, content_hash_id, report_date
        ), client_days AS (
            -- Tracking is active when at least one of the client's pages has data.
            SELECT client_hash_id, report_date, BOOL_OR(has_gsc AND versions = 1) AS tracked
            FROM daily GROUP BY client_hash_id, report_date
        ), checked AS (
            SELECT daily.*,
                versions = 1 AND has_gsc AS gsc_day,
                COALESCE(versions = 1 AND NOT has_gsc AND tracked AND impressions = 0
                         AND clicks = 0 AND position_sum = 0, FALSE) AS zero_day,
                versions = 1 AND NOT has_gsc AND NOT tracked AS untracked_day,
                COALESCE(versions = 1 AND NOT has_gsc AND tracked AND (impressions IS NULL
                         OR clicks IS NULL OR position_sum IS NULL), FALSE) AS blank_day,
                COALESCE(NOT has_gsc AND (impressions <> 0 OR clicks <> 0
                         OR position_sum <> 0), FALSE) AS filled_with_values
            FROM daily JOIN client_days USING (client_hash_id, report_date)
        ), windows(window_id, start_date, end_date) AS (VALUES {windows})
        SELECT window_id, client_hash_id, content_hash_id,
            SUM(source_rows)::BIGINT AS source_rows,
            SUM(source_rows - 1)::BIGINT AS source_duplicate_rows,
            COUNT(*) FILTER (WHERE versions > 1) AS conflicting_gsc_days,
            MIN(report_date) AS source_first_date, MAX(report_date) AS source_last_date,
            COUNT(*) FILTER (WHERE gsc_day) AS gsc_days,
            COUNT(*) FILTER (WHERE zero_day) AS zero_impression_days,
            COUNT(*) FILTER (WHERE untracked_day) AS untracked_days,
            COUNT(*) FILTER (WHERE blank_day) AS blank_days,
            COUNT(*) FILTER (WHERE gsc_day AND (impressions IS NULL OR
                clicks IS NULL OR position_sum IS NULL)) AS missing_gsc_rows,
            COUNT(*) FILTER (WHERE filled_with_values) AS zero_filled_rows_with_values,
            SUM(impressions) FILTER (WHERE gsc_day) AS impressions,
            SUM(clicks) FILTER (WHERE gsc_day) AS clicks,
            SUM(position_sum) FILTER (WHERE gsc_day) AS position_sum,
            SUM(impressions) FILTER (WHERE gsc_day AND
                report_date <= start_date + INTERVAL 14 DAY) AS early15,
            SUM(impressions) FILTER (WHERE gsc_day AND
                report_date > start_date + INTERVAL 14 DAY) AS late15
        FROM checked JOIN windows ON report_date BETWEEN start_date AND end_date
        GROUP BY window_id, client_hash_id, content_hash_id
        ORDER BY window_id, client_hash_id, content_hash_id
    """, params=[source]).df()


def monthly_parts(root, month):
    """Summaries for one monthly partition; the first run reads it from the warehouse."""
    cache = Path(root) / CACHE / f"month_{month}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError(f"Missing local summary for {month}; run once with warehouse access.")
    from huggingface_hub import HfFileSystem
    cache.parent.mkdir(parents=True, exist_ok=True)
    source = ("hf://datasets/FlyRank/internship-warehouse/"
              f"fact_content_daily_performance/month={month}/*.parquet")
    with duckdb.connect() as connection:
        connection.register_filesystem(HfFileSystem())
        connection.execute("SET memory_limit = '4GB'")
        connection.execute("SET threads = 4")
        print(f"Caching page summaries for {month}.")
        parts = summarize_month(connection, source)
    parts.to_parquet(cache, index=False)
    return parts


def load_window(root, start, end):
    """Page summaries for one 30-day window, combined across monthly partitions."""
    assert (start, end) in WINDOWS
    window_id = f"{start}_{end}"
    cache = Path(root) / CACHE / f"window_{window_id}.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
    else:
        parts = []
        for month in pd.period_range(start, end, freq="M").astype(str):
            summary = monthly_parts(root, month)
            parts.append(summary.loc[summary.window_id.eq(window_id)])
        parts = pd.concat(parts, ignore_index=True)
        grouped = parts.groupby(KEYS, sort=True)
        frame = grouped[COUNTS + TOTALS].sum(min_count=1).join(grouped.agg(
            source_first_date=("source_first_date", "min"),
            source_last_date=("source_last_date", "max"))).reset_index()
        frame.to_parquet(cache, index=False)
    assert not frame.duplicated(KEYS).any()
    return frame


def complete(window):
    """True when all 30 days are observed: Search Console data or a tracked zero day."""
    observed_days = window.gsc_days + window.zero_impression_days
    return (observed_days.eq(WINDOW_DAYS) & window.missing_gsc_rows.eq(0)
            & window.zero_filled_rows_with_values.eq(0))


def window_checks(window):
    """Page-day counts that show how a window's days were classified."""
    return {"pages": len(window),
            "page_days_with_impressions": int(window.gsc_days.sum()),
            "zero_impression_page_days": int(window.zero_impression_days.sum()),
            "untracked_page_days": int(window.untracked_days.sum()),
            "blank_page_days": int(window.blank_days.sum()),
            "conflicting_page_days": int(window.conflicting_gsc_days.sum()),
            "zero_filled_rows_with_values": int(window.zero_filled_rows_with_values.sum()),
            "complete_pages": int(complete(window).sum())}


def make_features(window):
    """The five feature-window signals for pages with 30 observed days and at least 100 impressions."""
    totals = window[TOTALS].fillna(0)
    eligible = complete(window) & totals.impressions.ge(100) & totals.early15.gt(0)
    frame = window.loc[eligible, KEYS].join(totals.loc[eligible])
    frame = frame.rename(columns={"impressions": FEATURES[0], "clicks": FEATURES[1]})
    frame["momentum_pct"] = 100 * (frame.late15 - frame.early15) / frame.early15
    frame["ctr_feature_30d_pct"] = 100 * frame[FEATURES[1]] / frame[FEATURES[0]]
    frame["weighted_position_feature_30d"] = (
        frame.position_sum / frame[FEATURES[0]]).where(frame.position_sum.gt(0))
    return frame[KEYS + FEATURES].replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)


def attach_outcomes(features, outcomes):
    """Add next-window impressions and the decline label; unknown when that window is incomplete."""
    done = complete(outcomes)
    targets = outcomes.loc[done, KEYS].assign(
        target_impressions=outcomes.loc[done, "impressions"].fillna(0))
    frame = features.merge(targets, on=KEYS, how="left", validate="one_to_one", sort=False)
    frame[LABEL] = (frame.target_impressions < 0.8 * frame[FEATURES[0]]).astype("Int64")
    frame.loc[frame.target_impressions.isna(), LABEL] = pd.NA
    return frame
