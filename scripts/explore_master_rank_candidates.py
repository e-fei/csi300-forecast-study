"""Explore post-hoc MASTER ranking blends on the existing formal ledger inputs."""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from formal_market import EX
from master_matrix_data import EVID
from master_seed_swap import DELIST, OLD
from rebalance_signals import schedule, select_limited
from run_development_account import date_range, summarize
from run_formal_ledgers import prepare, check_uncorroborated_splits


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "master-explore-20261206-a"
OUT = ROOT / "evidence" / RUN_ID
PRIVATE = ROOT / "private_runs" / RUN_ID


def percentile(frame, field):
    group = frame.groupby("date", sort=False)[field]
    return (group.rank(method="average") - 0.5) / group.transform("size")


def candidate_orders(data, master_weight):
    x = data[["date", "symbol", "close", "master_score", "momentum20_score"]].copy()
    x["master_pct"] = percentile(x, "master_score")
    x["momentum_pct"] = percentile(x, "momentum20_score")
    x["score"] = master_weight * x.master_pct + (1 - master_weight) * x.momentum_pct
    return x


def run_candidate(market, calendar, listing, halts, warnings, data, name, master_weight):
    x = candidate_orders(data, master_weight)
    for signal, next_open in schedule(calendar).items():
        group = x[x.date.eq(signal)].sort_values(
            ["score", "symbol"], ascending=[False, True]
        ).reset_index(drop=True)
        group["rank"] = np.arange(1, len(group) + 1)
        market.info[name, signal] = (
            next_open,
            list(zip(group["symbol"], group["rank"], group["close"])),
        )
    result = date_range(
        market,
        calendar[0],
        calendar[-1],
        2025,
        name,
        listing,
        halts,
        partial(select_limited, cap=EX["ranking_exit_cap"]),
    )
    check_uncorroborated_splits(pd.DataFrame(result["positions"]), calendar, warnings)
    summary = summarize(result)
    summary.update(model=name, master_weight=master_weight)
    return summary, result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(
        ROOT / "private_runs" / "master-cutoff-20261129-a" / "issued.csv.gz",
        float_precision="round_trip",
    )
    market, listing, halts, warnings, _, _ = prepare()
    blocked = halts | {(OLD, d) for d in market.calendar if d >= DELIST}
    calendar = market.calendar
    rows = []
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        name = f"master_momentum_{weight:.2f}"
        summary, result = run_candidate(
            market, calendar, listing, blocked, warnings, data, name, weight
        )
        rows.append(summary)
        pd.DataFrame(result["days"]).to_csv(PRIVATE / f"{name}-days.csv.gz", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "rank-candidates.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
