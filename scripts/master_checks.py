"""Acceptance checks on issued forecasts. Truth is attached only to an already sealed ledger."""
from dataclasses import replace

import numpy as np
import pandas as pd

from development_eval import daily_rank
from master_data import CFG, features, scaling, standardized
from master_network import Inputs, predictions


def issue(view, models, close, symbols, first, last):
    indices = np.flatnonzero((view.days >= first) & (view.days <= last))
    return pd.concat([pd.DataFrame(predictions(view, i, models, close, symbols, CFG)) for i in indices], ignore_index=True)


def coverage(issued, keys):
    pd.testing.assert_frame_equal(issued[['date', 'symbol']], keys.reset_index(drop=True), check_exact=True)
    if issued.duplicated(['date', 'symbol']).any() or not np.isfinite(issued[['predicted_close_t5_yuan', 'rank_score']]).all().all():
        raise ValueError('duplicate, missing or nonfinite issue')
    order = issued.sort_values(['date', 'rank_score', 'symbol'], ascending=[True, False, True]); by = order.groupby('date')
    np.testing.assert_array_equal(order.rank_position, by.cumcount()+1)
    return dict(issued=len(issued), days=by.ngroups, unique_keys=len(keys),
                min_names=int(by.size().min()), max_names=int(by.size().max()), missing_outputs=0)


def shock(q, cube, eligible, issued, models, mean, sd, asof):
    i = list(q.days).index(asof)
    if i+CFG['rank_exit'] >= len(q.days):
        raise ValueError('perturbation date needs observable later quotes')
    future = slice(i+1, None); missing = slice(i+1, i+CFG['rank_exit']+1)
    bars = q.stock.copy(); levels = q.index_close.copy()
    moves = 1.5 + np.arange(len(levels[i+1:])) % 7 / 10
    bars[future, :, :4] *= moves[:, None, None]; bars[future, :, 4:] /= moves[:, None, None]
    levels[future] *= moves[::-1]
    bars[missing] = np.nan  # no t+5 close or either entry/exit open for ANY name
    changed = replace(q, stock=bars, index_close=levels)
    altered, active = features(changed)
    np.testing.assert_array_equal(active[:i+1], eligible[:i+1]); np.testing.assert_array_equal(altered[:i+1], cube[:i+1])
    m2, s2, _, _ = scaling(q.days, altered, active)
    np.testing.assert_array_equal(m2, mean); np.testing.assert_array_equal(s2, sd)
    # Count observable truths at the probe BEFORE and AFTER the shock, independently of any labels table.
    ids = np.flatnonzero(active[i]); h, a, b = (CFG[k] for k in ('price_horizon', 'rank_entry', 'rank_exit'))
    def endpoint_counts(v):
        return (int(np.isfinite(v[i+h, ids, 3]).sum()), int((np.isfinite(v[i+a, ids, 0]) & np.isfinite(v[i+b, ids, 0])).sum()))
    real, erased = endpoint_counts(q.stock), endpoint_counts(bars)
    lost_eligible = int(np.sum(eligible[missing] & ~active[missing]))
    if not (min(real) > 0 and erased == (0, 0) and lost_eligible > 0 and not np.array_equal(levels[future], q.index_close[future])):
        raise ValueError('vacuous future quote perturbation')
    view = Inputs(q.days, standardized(altered, m2, s2), active, CFG['sequence'])
    replay = issue(view, models, bars[:, :, 3], q.symbols, CFG['first_test'], asof)
    ref = issued[issued.date.le(asof)].reset_index(drop=True)
    pd.testing.assert_frame_equal(replay, ref, check_exact=True)
    return dict(asof=asof, earlier_or_same_issued=len(ref), earlier_or_same_dates=ref.date.nunique(),
                probe_names=len(ids), originally_observable_price_endpoints=real[0], originally_observable_rank_endpoints=real[1],
                perturbed_price_endpoints=erased[0], perturbed_rank_endpoints=erased[1], changed_future_eligible_rows=lost_eligible,
                changed_issued_prices=0, changed_rank_scores=0, changed_ranks=0)


def evaluate(issued, truth):
    f = issued.merge(truth, on=['date', 'symbol'], how='outer', validate='one_to_one', indicator=True)
    if not f._merge.eq('both').all():
        raise ValueError('truth changed issued key set')
    good = f.future_close.notna(); price = f[good]; valid = f.gross.notna()
    metrics = []
    for name, col in [('MASTER', 'predicted_close_t5_yuan'), ('unchanged', 'close_yuan')]:
        err = (price[col]-price.future_close).abs()
        metrics.append(dict(task='price', model=name, issued=len(f), scored=len(price),
                            outside_window=int(f.price_date.eq('9999').sum()),
                            missing_in_window=int((~good & f.price_date.ne('9999')).sum()),
                            scored_days=price.date.nunique(), mae_yuan=err.mean(), mean_abs_error_pct_of_close=(100*err/price.close_yuan).mean()))
    ic = daily_rank(f[valid].rename(columns={'rank_score': 'score', 'gross': 'actual'}), CFG['rank_min_names']).dropna()
    metrics.append(dict(task='ranking', model='MASTER', issued=len(f), scored=int(valid.sum()),
                        outside_window=int(f.exit.eq('9999').sum()), missing_in_window=int((~valid & f.exit.ne('9999')).sum()),
                        scored_days=len(ic), mean_daily_rank_ic=ic.mean()))
    end = f[f.date.eq(CFG['last_test'])]; top = f.rank_position.le(10)
    if end.empty or end[['future_close', 'gross']].notna().any().any() or int((top & ~valid).sum()) == 0:
        raise ValueError('unanswered tail not retained in the issue ledger')
    counts = dict(last_day=str(end.date.iloc[0]), last_day_issued=len(end), last_day_scored_price=0, last_day_scored_rank=0,
                  top10_issued=int(top.sum()), top10_without_rank_answer=int((top & ~valid).sum()),
                  top10_in_window_without_rank_answer=int((top & ~valid & f.exit.ne('9999')).sum()))
    return pd.DataFrame(metrics), counts
