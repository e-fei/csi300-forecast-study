"""Validate a small set of ranking/risk candidates on the locked development years."""
from copy import copy
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd

from account_common import ROOT, recorded
from account_market import Market
from build_lightgbm_labels import checked, save, sealed
from check_development_account import verify_tables
from fetch_issuer_halts import resolve
from historical_gap_quotes import disclosures
from rebalance_signals import schedule, select_limited
from run_development_account import corporate_evidence, one, summarize


RUN_ID = "master-explore-20261206-d"
OUT = ROOT / "evidence" / RUN_ID
PRIVATE = ROOT / "private_runs" / RUN_ID
MODEL_RUN = ROOT / "private_runs" / "model-20261128-a"
FACTOR_PACK = MODEL_RUN / "factor-panel.npz"
LIGHTGBM_CONFIG = json.loads((ROOT / "configs" / "lightgbm-revision-v1.json").read_bytes())
REPAIR_CONFIG = json.loads((ROOT / "configs" / "history-repair-v1.json").read_bytes())
YEARS = [2022, 2023, 2024]
MODELS = [
    "momentum20",
    "lgb_mom75",
    "mom75_lowvol25",
    "lgb_mom75_bearhalf",
    "mom75_lowvol25_bearhalf",
]


def pct(frame, field):
    group = frame.groupby("date", sort=False)[field]
    return (group.rank(method="average") - 0.5) / group.transform("size")


def load_factors():
    with np.load(FACTOR_PACK, allow_pickle=False) as z:
        names = list(z["features"])
        if "vol20" not in names:
            raise ValueError("factor pack has no vol20")
        return pd.DataFrame({
            "date": z["date"],
            "symbol": z["symbol"],
            "vol20": z["X"][:, names.index("vol20")],
        })


def load_scores(factors):
    frames = []
    for year in YEARS:
        path = MODEL_RUN / "issued" / f"{year}.csv.gz"
        frame = pd.read_csv(
            path,
            usecols=["date", "symbol", "close", "momentum20__rank_score", "lightgbm__rank_score"],
            float_precision="round_trip",
        )
        frame = frame.merge(factors, on=["date", "symbol"], validate="one_to_one")
        frame["momentum_pct"] = pct(frame, "momentum20__rank_score")
        frame["lgb_pct"] = pct(frame, "lightgbm__rank_score")
        frame["lowvol_pct"] = 1.0 - pct(frame, "vol20")
        frame["lgb_mom75"] = 0.75 * frame.momentum_pct + 0.25 * frame.lgb_pct
        frame["mom75_lowvol25"] = 0.75 * frame.momentum_pct + 0.25 * frame.lowvol_pct
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def decision_inputs(scores):
    info = {}
    for year in YEARS:
        frame = scores[scores.date.str.startswith(str(year))]
        dates = [d for d in sorted(frame.date.unique())]
        appointments = schedule(dates)
        for model in MODELS:
            base = "momentum20__rank_score" if model == "momentum20" else model.replace("_bearhalf", "")
            for date, next_open in appointments.items():
                group = frame[frame.date.eq(date)].copy()
                group["score"] = group[base]
                group = group.sort_values(["score", "symbol"], ascending=[False, True]).reset_index(drop=True)
                group["rank"] = np.arange(1, len(group) + 1)
                info[model, date] = (
                    next_open,
                    list(zip(group["symbol"], group["rank"], group["close"])),
                )
    return info


def market_regime(market):
    index = pd.Series(market.total, dtype="float64").sort_index()
    return (index / index.shift(20) - 1).to_dict()


def run_one(market, year, model, listing, halts, regime):
    view = copy(market)
    if model.endswith("_bearhalf"):
        base_fraction = market.fraction
        view.fraction = lambda y, d: base_fraction(y, d) * (0.5 if regime[d] < 0 else 1.0)
    return one(
        view,
        year,
        model,
        listing,
        halts,
        partial(select_limited, cap=2),
        execution="prefunded",
    )


def main():
    sources = [
        "scripts/validate_rank_risk_history.py",
        "scripts/run_development_account.py",
        "scripts/account_market.py",
        "scripts/account_ledger.py",
        "scripts/event_ledger.py",
        "scripts/rebalance_signals.py",
        "scripts/check_development_account.py",
        "scripts/fetch_issuer_halts.py",
        "configs/development-account-v1.json",
        "configs/development-input-lock-v1.json",
        "configs/lightgbm-revision-v1.json",
        "configs/history-repair-v1.json",
    ]
    with recorded(
        RUN_ID,
        sources,
        "Historical validation of a small post-hoc ranking/risk candidate set; no formal-period data",
    ) as (out, local, meta, log):
        factors = load_factors()
        scores = load_scores(factors)
        info = decision_inputs(scores)
        market = Market(info)
        if market.calendar != sorted(market.calendar):
            raise ValueError("development calendar is not sorted")
        listing, halts = corporate_evidence(market.calendar, LIGHTGBM_CONFIG["notices_parent"])
        hm, hhash = sealed(REPAIR_CONFIG["halts_run"])
        verified = checked(
            ROOT / "evidence" / REPAIR_CONFIG["halts_run"] / "verified.json",
            hm["public_files"]["verified.json"],
        )
        halts.update(resolve(market, json.loads(verified.read_bytes())["intervals"]))
        disclosures(REPAIR_CONFIG)
        halts.update(resolve(market, REPAIR_CONFIG["valuation_only_halts"]))
        regime = market_regime(market)
        rows = []
        tables = {"days": [], "orders": [], "positions": [], "decisions": [], "equities": [], "stale_marks": []}
        for year in YEARS:
            for model in MODELS:
                account = run_one(market, year, model, listing, halts, regime)
                stats = summarize(account)
                rows.append(dict(year=year, model=model, **stats))
                for name, values in account.items():
                    if values:
                        tables.setdefault(name, []).extend(dict(year=year, model=model, **row) for row in values)
                log(f"{year} {model}: {stats['return_pct']:+.2f}% return, {stats['max_dd_pct']:.2f}% max drawdown")
        metrics = pd.DataFrame(rows)
        frames = {name: pd.DataFrame(values) for name, values in tables.items() if values}
        checks = verify_tables(
            *(frames[name] for name in ("days", "orders", "positions", "equities")),
            metrics,
            prefunded=True,
            group_key="year",
        )
        for name, frame in frames.items():
            save(frame, local / f"{name}.csv.gz")
        save(metrics, out / "comparison.csv")
        meta.update(
            years=YEARS,
            models=MODELS,
            score_inputs="signal-close scores plus trailing vol20 from factor-panel.npz",
            halt_manifest=hhash,
            reconciliation=checks,
            accounts=len(metrics),
        )
        log(f"{len(metrics)} accounts reconciled; max daily NAV difference is {max(r['max_nav_difference_cent'] for r in checks)} cents.")
        print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
