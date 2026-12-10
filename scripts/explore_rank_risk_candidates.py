"""Focused post-hoc exploration of ranking and drawdown controls.

This run is explicitly exploratory: the formal-period outcomes were already
published before these candidates were defined.  It reuses the frozen formal
ledger and only builds scores from signal-close inputs.
"""
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from formal_market import EX
from master_seed_swap import DELIST, OLD
from rebalance_signals import schedule, select_limited
from run_development_account import date_range, summarize
from check_development_account import verify_tables
from run_formal_ledgers import prepare, check_uncorroborated_splits


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "master-explore-20261206-e"
OUT = ROOT / "evidence" / RUN_ID
PRIVATE = ROOT / "private_runs" / RUN_ID
BASE = ROOT / "private_runs" / "master-cutoff-20261129-a"
PREVIOUS = ROOT / "private_runs" / "master-explore-20261206-a"


def percentile(frame, field):
    group = frame.groupby("date", sort=False)[field]
    return (group.rank(method="average") - 0.5) / group.transform("size")


def feature_inputs(base):
    """Read only current-day standardized features from the cutoff issue pack."""
    import json

    with np.load(BASE / "cutoff" / "issue.npz", allow_pickle=False) as z:
        days = z["days"]
        symbols = z["symbols"]
        x = z["x"]
        eligible = z["eligible"]
    scaler = json.loads((BASE / "cutoff" / "scaler.json").read_bytes())
    names = list(scaler["features"])
    rows = []
    for i, date in enumerate(days):
        if not ("2025-10-10" <= date <= "2026-10-23"):
            continue
        ids = np.flatnonzero(eligible[i])
        if not len(ids):
            continue
        # Cross-sectional ranks are invariant to the fixed training scaler.
        rows.append(pd.DataFrame(x[i, ids], columns=names).assign(
            date=date, symbol=symbols[ids]
        ))
    factors = pd.concat(rows, ignore_index=True)
    keys = ["date", "symbol"]
    expected = base[keys].sort_values(keys).reset_index(drop=True)
    actual = factors[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    return factors


def market_regime(market):
    index = pd.Series(market.total, dtype="float64").sort_index()
    ret20 = index / index.shift(20) - 1
    return ret20.to_dict()


def candidate_scores(base, factors, regime):
    data = base[["date", "symbol", "close", "momentum20_score", "repaired_score"]].copy()
    master12 = pd.read_csv(
        PREVIOUS / "ranking-s0-issued.csv.gz",
        usecols=["date", "symbol", "master_score"],
        float_precision="round_trip",
    ).rename(columns={"master_score": "master12_score"})
    data = data.merge(master12, on=["date", "symbol"], validate="one_to_one")
    data = data.merge(
        factors[["date", "symbol", "vol20", "down20"]],
        on=["date", "symbol"], validate="one_to_one",
    )
    data["mkt_ret20"] = data["date"].map(regime)

    for field in ["momentum20_score", "repaired_score", "master12_score"]:
        data[field + "_pct"] = percentile(data, field)
    for field in ["vol20", "down20"]:
        data[field + "_pct"] = percentile(data, field)
    data["lowvol_pct"] = 1.0 - data["vol20_pct"]
    data["lowdown_pct"] = 1.0 - data["down20_pct"]

    scores = {
        "momentum20": data.momentum20_score_pct,
        "master12_mom75": 0.25 * data.master12_score_pct + 0.75 * data.momentum20_score_pct,
        "lgb_mom75": 0.25 * data.repaired_score_pct + 0.75 * data.momentum20_score_pct,
        "tri_mom50_lgb25_master25": (
            0.50 * data.momentum20_score_pct
            + 0.25 * data.repaired_score_pct
            + 0.25 * data.master12_score_pct
        ),
        "mom75_lowvol25": 0.75 * data.momentum20_score_pct + 0.25 * data.lowvol_pct,
        "mom75_lowdown25": 0.75 * data.momentum20_score_pct + 0.25 * data.lowdown_pct,
    }
    return data, scores


def issue_market_info(market, data, name, score):
    for signal, next_open in schedule(market.calendar).items():
        group = data[data.date.eq(signal)].copy()
        group["score"] = score.loc[group.index].to_numpy()
        group = group.sort_values(["score", "symbol"], ascending=[False, True]).reset_index(drop=True)
        group["rank"] = np.arange(1, len(group) + 1)
        market.info[name, signal] = (
            next_open,
            list(zip(group["symbol"], group["rank"], group["close"])),
        )


def run_candidate(market, calendar, listing, blocked, warnings, data, name, score, regime_mode):
    view = copy(market)
    base_fraction = market.fraction
    if regime_mode == "bearhalf":
        view.fraction = lambda year, date: base_fraction(year, date) * (
            0.5 if data.loc[data.date.eq(date), "mkt_ret20"].iloc[0] < 0 else 1.0
        )
    elif regime_mode != "dynamic":
        raise ValueError("unknown regime mode: " + regime_mode)
    issue_market_info(view, data, name, score)
    result = date_range(
        view,
        calendar[0],
        calendar[-1],
        2025,
        name,
        listing,
        blocked,
        partial(select_limited, cap=EX["ranking_exit_cap"]),
    )
    check_uncorroborated_splits(pd.DataFrame(result["positions"]), calendar, warnings)
    summary = summarize(result)
    summary.update(account="formal", model=name, regime=regime_mode)
    return summary, result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(BASE / "issued.csv.gz", float_precision="round_trip")
    factors = feature_inputs(base)
    market, listing, halts, warnings, independent, _ = prepare()
    blocked = halts | {(OLD, d) for d in market.calendar if d >= DELIST}
    regime = market_regime(market)
    data, scores = candidate_scores(base, factors, regime)
    rows = []
    ledger_tables = {"days": [], "orders": [], "positions": [], "equities": []}
    plans = [
        ("momentum20", "momentum20", "dynamic"),
        ("master12_mom75", "master12_mom75", "dynamic"),
        ("lgb_mom75", "lgb_mom75", "dynamic"),
        ("tri_mom50_lgb25_master25", "tri_mom50_lgb25_master25", "dynamic"),
        ("mom75_lowvol25", "mom75_lowvol25", "dynamic"),
        ("mom75_lowdown25", "mom75_lowdown25", "dynamic"),
        ("master12_mom75_bearhalf", "master12_mom75", "bearhalf"),
        ("lgb_mom75_bearhalf", "lgb_mom75", "bearhalf"),
        ("mom75_lowvol25_bearhalf", "mom75_lowvol25", "bearhalf"),
    ]
    for name, score_name, regime_mode in plans:
        summary, result = run_candidate(
            market, market.calendar, listing, blocked, warnings,
            data, name, scores[score_name], regime_mode,
        )
        rows.append(summary)
        for table_name, table_rows in result.items():
            if table_name in ledger_tables and table_rows:
                ledger_tables[table_name].extend(
                    dict(account="formal", model=name, **row) for row in table_rows
                )
        pd.DataFrame(result["days"]).to_csv(
            PRIVATE / f"{name}-days.csv.gz", index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
        )
        pd.DataFrame(result["orders"]).to_csv(
            PRIVATE / f"{name}-orders.csv.gz", index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
        )
    table = pd.DataFrame(rows).sort_values(
        ["return_pct", "max_dd_pct"], ascending=[False, True]
    )
    table.to_csv(OUT / "comparison.csv", index=False, float_format="%.9f")
    audited = {name: pd.DataFrame(rows) for name, rows in ledger_tables.items()}
    if not audited["equities"].size:
        audited["equities"] = pd.DataFrame(
            columns=["account", "model", "date", "symbol", "event"]
        )
    checks = verify_tables(
        audited["days"], audited["orders"], audited["positions"], audited["equities"],
        table, prefunded=True, group_key="account", market_inputs=independent,
    )
    pd.DataFrame(checks).to_csv(OUT / "reconciliation.csv", index=False)
    for name, frame in audited.items():
        frame.to_csv(
            PRIVATE / f"{name}.csv.gz", index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
        )
    data[["date", "symbol", "mkt_ret20", "vol20", "down20"]].to_csv(
        PRIVATE / "signal-inputs.csv.gz", index=False,
        compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
