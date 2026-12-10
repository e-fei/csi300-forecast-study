"""Evaluate one exploratory MASTER ranking checkpoint on the existing formal period."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_master_seeds import outcomes
from development_eval import daily_rank
from explore_master_rank_candidates import run_candidate
from master_matrix_fit import BASE, model_for
from master_network import Inputs
from master_seed_swap import DELIST, OLD
from run_formal_ledgers import prepare


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "private_runs" / "master-cutoff-20261129-a"
DEFAULT_WEIGHT = ROOT / "private_runs" / "master-explore-20261206-a" / "ranking-s0-mse-e12-lr1e-05.pt"
OUT = ROOT / "evidence" / "master-explore-20261206-a"
PRIVATE = ROOT / "private_runs" / "master-explore-20261206-a"


def issue(weight_path):
    with np.load(PARENT / "cutoff" / "issue.npz", allow_pickle=False) as z:
        view = Inputs(z["days"], z["x"], z["eligible"], BASE["sequence"])
        symbols, close = z["symbols"], z["close"]
    model = model_for("full", 0, torch.device("cpu"))
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    model.eval()
    days = np.flatnonzero((view.days >= "2025-10-10") & (view.days <= "2026-10-23"))
    rows = []
    with torch.inference_mode():
        for i in days:
            ids, x = view.day(int(i))
            score = model(x).numpy().astype(float)
            rows.append(pd.DataFrame({"date": view.days[i], "symbol": symbols[ids], "close": close[i, ids], "master_score": score}))
    return pd.concat(rows, ignore_index=True)


def main(weight_path):
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(PARENT / "issued.csv.gz", float_precision="round_trip")
    new = issue(weight_path)
    keys = ["date", "symbol"]
    assert len(new) == len(base) and not new.duplicated(keys).any()
    assert new[keys].equals(base[keys])
    new.to_csv(PRIVATE / "ranking-s0-issued.csv.gz", index=False)
    data = base[["date", "symbol", "close", "momentum20_score"]].copy()
    data["master_score"] = new.master_score.to_numpy()

    market, listing, halts, warnings, _, _ = prepare()
    blocked = halts | {(OLD, d) for d in market.calendar if d >= DELIST}
    rows = []
    for weight in (1.0, 0.25):
        name = "master_long_s0" if weight == 1.0 else "master_long_momentum_s0"
        summary, _ = run_candidate(market, market.calendar, listing, blocked, warnings, data, name, weight)
        rows.append(summary)

    exam = outcomes(base[["date", "symbol", "target_date_in_period"]], market, warnings)
    scored = exam[["date", "symbol", "gross"]].merge(data[["date", "symbol", "master_score"]], on=["date", "symbol"], validate="one_to_one")
    ic = daily_rank(scored.rename(columns={"master_score": "score", "gross": "actual"}), 10).dropna()
    report = pd.DataFrame(rows)
    report["mean_daily_rank_ic"] = float(ic.mean())
    report["rank_days"] = int(len(ic))
    report["checkpoint"] = str(weight_path)
    report.to_csv(OUT / f"training-eval-{weight_path.stem}.csv", index=False)
    print(report.to_string(index=False))
    print(json.dumps({"rank_days": len(ic), "mean_daily_rank_ic": float(ic.mean())}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight", type=Path, default=DEFAULT_WEIGHT)
    args = parser.parse_args()
    main(args.weight)
