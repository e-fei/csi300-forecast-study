"""Score the already issued shortlists and compare accounts with a lagged-exposure index.

Run with the original project interpreter and private data. Only the five aggregate
rows are needed by build_task2_paper.py. No trading or model choice uses these checks.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from check_qlib_results import FINAL, FIRST, ROOT, archived, export_labels


def diagnostics():
    fm = json.loads((ROOT/'evidence'/FINAL/'result.json').read_bytes())
    bm = json.loads((ROOT/'evidence'/FIRST/'manifest.json').read_bytes())
    signals = archived(FINAL, fm, 'issued.csv.gz')
    ledger = pd.concat([archived(FIRST, bm, 'days.csv.gz'), archived(FINAL, fm, 'days.csv.gz')])
    summary = archived(FINAL, fm, 'five-accounts.csv').set_index('model')
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'realized.csv.gz'
        export_labels(path)
        labels = pd.read_csv(path, float_precision='round_trip')
    joined = signals.merge(labels, on=['date','symbol'], validate='one_to_one')
    assert len(joined) == len(labels) == len(signals) == 61895
    assert joined.gross.count() == 60369
    subset = joined.loc[joined.next_rebalance_open.notna()].copy()
    pool = subset.groupby('date').gross.mean().dropna()
    assert len(pool) == 50 and subset.date.nunique() == 51
    rows = []
    for key, ref in summary.iterrows():
        # Use the actual issued ranks. Never promote the 11th name if a label is missing.
        top = subset.loc[subset[key+'_rank'].le(10) & subset.date.isin(pool.index)]
        assert top.groupby('date').size().eq(10).all()
        grouped = top.groupby('date').gross
        gap = (grouped.mean() - pool) * 100
        assert len(gap) == len(pool) and gap.notna().all()
        daily = ledger.loc[ledger.model.eq(key)].sort_values('date')
        assert len(daily) == daily.date.nunique() == 252
        w = daily.stock_cent / daily.nav_cent
        assert w.between(0,1).all()
        daily_index = daily.h00300.pct_change(fill_method=None)
        scaled = 100 * ((1 + w.shift(1)*daily_index).iloc[1:].prod() - 1)
        base = 100 * (daily.h00300.iloc[-1] / daily.h00300.iloc[0] - 1)
        net = 100 * (daily.nav_cent.iloc[-1] / daily.nav_cent.iloc[0] - 1)
        np.testing.assert_allclose([net, base, net-base], [ref.return_pct, ref.benchmark_pct, ref.excess_pp],
                                   atol=1e-9, rtol=0)
        rows.append(dict(model=key, dates=len(gap), top_observed=grouped.count().sum(),
                         top_pct=100*grouped.mean().mean(), universe_pct=100*pool.mean(),
                         gap_pp=gap.mean(), wins=(gap>0).sum(), lagged_index_pct=scaled,
                         exposure_gap_pp=scaled-base, net_minus_lagged_pp=net-scaled))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    result = parser.parse_args()
    diagnostics().to_csv(result.output, index=False, float_format='%.12g')
