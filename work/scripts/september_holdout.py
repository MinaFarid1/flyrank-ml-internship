"""Reproduce the September rule test, from the repo root.
After gated warehouse access and hf auth login, run work/notebooks/w05_model.ipynb
to generate the gitignored work/outputs/cache/fixed_four_pair_models.joblib split.

hf download FlyRank/internship-warehouse fact_content_daily_performance/month=2025-08/data_0.parquet fact_content_daily_performance/month=2025-09/data_0.parquet --repo-type dataset --revision 50cbf7c3909d07be4d1b5906b4d09e882e5acbf2 --local-dir work/outputs/private/warehouse
python work/scripts/september_holdout.py freeze work/outputs/private/warehouse/fact_content_daily_performance/month=2025-08/data_0.parquet
python work/scripts/september_holdout.py score work/outputs/private/warehouse/fact_content_daily_performance/month=2025-09/data_0.parquet
python work/scripts/september_holdout.py sensitivity work/outputs/private/warehouse/fact_content_daily_performance/month=2025-09/data_0.parquet

Score is the locked result; sensitivity is the post-hoc missing-day check."""
import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import joblib
import pandas as pd

from data_helpers import FEATURES, KEYS, LABEL, WINDOWS, attach_outcomes, make_features, summarize_month

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/outputs"
LOCK = OUT / "private/august_rankings.csv"
PROTOCOL = ROOT / "work/september_holdout.md"
RECEIPT = OUT / "september_holdout_lock.json"
VOLUME = FEATURES[0]


def digest(content):
    return hashlib.sha256(content).hexdigest()


def write_once(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to replace {path.name}")
    else:
        with path.open("xb") as f:
            f.write(content)


def as_json(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def summarize(source, start, end):
    with duckdb.connect() as db:
        n = db.execute("select count(distinct report_date) from read_parquet(?) "
                       "where report_date between ?::date and ?::date", [source, start, end]).fetchone()[0]
        if n != 30:
            raise ValueError("The partition lacks 30 days of source coverage")
        WINDOWS.append((start, end))
        try:
            table = summarize_month(db, source)
        finally:
            WINDOWS.pop()
    return table.loc[table.window_id.eq(start + "_" + end)]


def freeze(source):
    bundle = OUT / "cache/fixed_four_pair_models.joblib"
    if not bundle.is_file():
        raise FileNotFoundError("Run work/notebooks/w05_model.ipynb first to generate the saved client split.")
    clients = joblib.load(bundle)["test_clients"]
    pages = make_features(summarize(source, "2025-08-02", "2025-08-31"))
    pages = pages.loc[pages[KEYS[0]].isin(clients)].copy()
    pages["loss"] = -pages.momentum_pct
    pages["rule"] = pages.loss.where(pages[VOLUME].ge(500) & pages.loss.ge(20), 0)
    blocks = []
    for name, pool, by in [("Filtered momentum", pages[pages[VOLUME].ge(500)], "loss"),
                           ("Week 4", pages, "rule"), ("Plain momentum", pages, "loss")]:
        ordered = pool.sort_values([by, VOLUME, *KEYS], ascending=[False, False, True, True])
        blocks.append(ordered[KEYS + [VOLUME]].assign(method=name, rank=range(1, len(pool)+1)))
    ranked = pd.concat(blocks)
    content = ranked.to_csv(index=False, lineterminator="\n").encode()
    LOCK.parent.mkdir(exist_ok=True)
    write_once(LOCK, content)
    receipt = {"protocol": digest(PROTOCOL.read_text(encoding="utf8").encode()), "rankings": digest(content),
               "pools": {name: len(rows) for name, rows in ranked.groupby("method")}}
    write_once(RECEIPT, as_json(receipt))
    print(receipt)


def locked_rankings():
    receipt = json.loads(RECEIPT.read_bytes())
    assert receipt["protocol"] == digest(PROTOCOL.read_text(encoding="utf8").encode())
    assert receipt["rankings"] == digest(LOCK.read_bytes())
    return pd.read_csv(LOCK, dtype={k: str for k in KEYS})


def score(source):
    rankings = locked_rankings()
    labels = summarize(source, "2025-09-01", "2025-09-30")
    reference = rankings.loc[rankings.method.eq("Filtered momentum") & rankings["rank"].le(50)]
    keys = set(reference[KEYS].itertuples(index=False, name=None))
    result = {}
    for name in ["Filtered momentum", "Week 4", "Plain momentum"]:
        rows = rankings.loc[rankings.method.eq(name)]
        table = attach_outcomes(rows, labels)
        assert len(table) == len(rows)
        top = table.loc[table["rank"].le(50)]
        counts = top[KEYS[0]].value_counts()
        result[name] = dict(pool=len(rows), pool_clients=int(rows[KEYS[0]].nunique()),
                            known=int(table[LABEL].count()), pool_declines=int(table[LABEL].eq(1).sum()),
                            picks=len(top), hits=int(top[LABEL].eq(1).sum()), unknown=int(top[LABEL].isna().sum()),
                            clients=len(counts), largest_client=int(counts.max()) if len(counts) else 0,
                            overlap=len(keys & set(top[KEYS].itertuples(index=False, name=None))))
    write_once(OUT / "september_holdout_results.json", as_json(result))
    print(json.dumps(result, indent=2))


def sensitivity(source):
    """Post-hoc outcome check only: retain every August rank and eligibility decision."""
    rankings = locked_rankings()
    labels = summarize(source, "2025-09-01", "2025-09-30")
    with duckdb.connect() as db:
        coverage = db.execute("""
            select client_hash_id, count(distinct report_date) as active_days
            from read_parquet(?) where gsc_data_available and gsc_impressions > 0
              and report_date between date '2025-09-01' and date '2025-09-30'
            group by client_hash_id
        """, [source]).df()
    result = {}
    for name, rows in rankings.groupby("method", sort=False):
        t = rows.merge(labels, on=KEYS, how="left", validate="one_to_one")
        t = t.merge(coverage, on=KEYS[0], how="left", validate="many_to_one")
        # Specific to this sparse partition: no tracking gaps or ambiguous stored rows.
        assert t.active_days.eq(30).all()
        issues = ["conflicting_gsc_days", "blank_days", "missing_gsc_rows",
                  "zero_filled_rows_with_values", "untracked_days", "zero_impression_days"]
        assert not t[issues].fillna(0).any().any()
        t["absent"] = 30 - t.gsc_days.fillna(0)
        t["ratio"] = t.impressions.fillna(0) / t[VOLUME]
        t["decline"] = t["ratio"].lt(0.8)
        top = t[t["rank"].le(50)]
        inc = top[top.absent.gt(0)]
        result[name] = dict(hits=int(top.decline.sum()), picks=len(top),
                            pool_hits=int(t.decline.sum()), pool=len(t), incomplete=len(inc),
                            missing_days=[int(inc.absent.min()), int(inc.absent.max())],
                            observed_pct=[round(100*inc.ratio.min(),1), round(100*inc.ratio.max(),1)])
    write_once(OUT / "september_missing_days_sensitivity.json", as_json(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["freeze", "score", "sensitivity"])
    parser.add_argument("partition")
    args = parser.parse_args()
    {"freeze": freeze, "score": score, "sensitivity": sensitivity}[args.step](args.partition)
