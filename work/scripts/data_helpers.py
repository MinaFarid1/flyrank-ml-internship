"""Load cached 30-day page summaries and build the five review signals."""
from pathlib import Path
import os

import duckdb
import numpy as np
import pandas as pd

KEYS = ["client_hash_id", "content_hash_id"]
FEATURES = ["impressions_feature_30d", "clicks_feature_30d",
            "ctr_feature_30d_pct", "weighted_position_feature_30d", "momentum_pct"]
LABEL = "is_declining_label"
MONTHLY_WINDOWS = [("2026-03-02", "2026-03-31"), ("2026-04-01", "2026-04-30"),
                   ("2026-05-02", "2026-05-31"), ("2026-06-01", "2026-06-30")]
WINDOWS = MONTHLY_WINDOWS + [
    ("2025-10-02", "2025-10-31"), ("2025-11-01", "2025-11-30"),
    ("2025-11-02", "2025-12-01"), ("2025-12-02", "2025-12-31"),
    ("2026-01-01", "2026-01-30"),
    ("2025-12-31", "2026-01-29"), ("2026-01-30", "2026-02-28"),
    ("2026-01-31", "2026-03-01"), ("2026-04-02", "2026-05-01"),
]


def summarize_month(connection, source):
    """Count matching daily repeats once; conflicting days lose coverage."""
    windows = ", ".join(f"('{start}_{end}', DATE '{start}', DATE '{end}')"
                        for start, end in WINDOWS)
    return connection.sql(f"""
        WITH daily AS (
            SELECT client_hash_id, content_hash_id, report_date,
                COUNT(*) AS source_rows,
                COUNT(DISTINCT struct_pack(available := gsc_data_available,
                    impressions := gsc_impressions, clicks := gsc_clicks,
                    position_sum := gsc_sum_position)) AS versions,
                BOOL_AND(gsc_data_available IS TRUE) AS gsc_available,
                MAX(gsc_impressions) AS impressions, MAX(gsc_clicks) AS clicks,
                MAX(gsc_sum_position) AS position_sum
            FROM read_parquet(?)
            GROUP BY client_hash_id, content_hash_id, report_date
        ), checked AS (
            SELECT *, versions = 1 AND gsc_available AS available FROM daily
        ), windows(window_id, start_date, end_date) AS (VALUES {windows})
        SELECT window_id, client_hash_id, content_hash_id,
            SUM(source_rows)::BIGINT AS source_rows, 0::BIGINT AS duplicate_rows,
            SUM(source_rows - 1)::BIGINT AS source_duplicate_rows,
            COUNT(*) FILTER (WHERE versions > 1) AS conflicting_gsc_days,
            MIN(report_date) AS source_first_date, MAX(report_date) AS source_last_date,
            COUNT(*) FILTER (WHERE available) AS gsc_days,
            COUNT(*) FILTER (WHERE available AND (impressions IS NULL OR
                clicks IS NULL OR position_sum IS NULL)) AS missing_gsc_rows,
            SUM(impressions) FILTER (WHERE available) AS impressions,
            SUM(clicks) FILTER (WHERE available) AS clicks,
            SUM(position_sum) FILTER (WHERE available) AS position_sum,
            SUM(impressions) FILTER (WHERE available AND
                report_date <= start_date + INTERVAL 14 DAY) AS early15,
            SUM(impressions) FILTER (WHERE available AND
                report_date > start_date + INTERVAL 14 DAY) AS late15
        FROM checked JOIN windows ON report_date BETWEEN start_date AND end_date
        GROUP BY window_id, client_hash_id, content_hash_id
        ORDER BY window_id, client_hash_id, content_hash_id
    """, params=[source]).df()


def monthly_parts(root, month):
    folder = Path(root) / "work/outputs/cache/page_windows"
    cache = folder / f"month_{month}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError(f"Missing local summary for {month}; run once with warehouse access.")
    from huggingface_hub import HfFileSystem
    folder.mkdir(parents=True, exist_ok=True)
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
    """Reuse existing summaries; a first run reads each source month once."""
    assert (start, end) in WINDOWS
    outputs = Path(root) / "work/outputs"
    window_id = f"{start}_{end}"
    cache = outputs / "cache/multi_period" / f"window_{window_id}.parquet"
    original = outputs / f"w04_audit_{start[:7]}_v1.parquet"
    # Reuse the existing monthly summaries.
    if (start, end) in MONTHLY_WINDOWS and original.exists():
        frame = pd.read_parquet(original)
    elif cache.exists():
        frame = pd.read_parquet(cache)
    else:
        parts = []
        for month in pd.period_range(start, end, freq="M").astype(str):
            summary = monthly_parts(root, month)
            parts.append(summary.loc[summary.window_id.eq(window_id)])
        parts = pd.concat(parts, ignore_index=True)
        sums = ["source_rows", "duplicate_rows", "source_duplicate_rows", "conflicting_gsc_days", "gsc_days",
                "missing_gsc_rows", "impressions", "clicks", "position_sum", "early15", "late15"]
        grouped = parts.groupby(KEYS, sort=True)
        frame = grouped[sums].sum(min_count=1).join(grouped.agg(
            source_first_date=("source_first_date", "min"),
            source_last_date=("source_last_date", "max"))).reset_index()
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cache, index=False)
    assert not frame.duplicated(KEYS).any()
    return frame


def make_features(month):
    eligible = (month.gsc_days.eq(30) & month.missing_gsc_rows.eq(0)
                & month.impressions.ge(100) & month.early15.gt(0))
    frame = month.loc[eligible, KEYS + ["impressions", "clicks", "position_sum", "early15", "late15"]].copy()
    frame = frame.rename(columns={"impressions": FEATURES[0], "clicks": FEATURES[1]})
    frame["momentum_pct"] = 100 * (frame.late15 - frame.early15) / frame.early15
    frame["ctr_feature_30d_pct"] = 100 * frame.clicks_feature_30d / frame.impressions_feature_30d
    frame["weighted_position_feature_30d"] = (frame.position_sum / frame.impressions_feature_30d).where(frame.position_sum.gt(0))
    return frame[KEYS + FEATURES].replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)


def attach_outcomes(features, outcomes):
    complete = outcomes.gsc_days.eq(30) & outcomes.missing_gsc_rows.eq(0) & outcomes.impressions.notna()
    targets = outcomes.loc[complete, KEYS + ["impressions"]].rename(columns={"impressions": "target_impressions"})
    frame = features.merge(targets, on=KEYS, how="left", validate="one_to_one", sort=False)
    frame[LABEL] = (frame.target_impressions < 0.8 * frame[FEATURES[0]]).astype("Int64")
    frame.loc[frame.target_impressions.isna(), LABEL] = pd.NA
    return frame
