"""Independent replay from a date-limited raw quote slice and the dated roster; no performance scores."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from audit_event_data import basket
from build_lightgbm_labels import checked
from development_panel import monthly_members
from fetch_model_history import input_sources, prev_month
from formal_members import inventory, main_names, read
from issue_formal import positions
from master_cutoff_data import EFINAL, FINAL, from_roster
from master_data import CFG, features, standardized
from master_matrix_data import EVID, PLAN, STORE, scaler
from master_matrix_fit import atom, digest, model_for
from master_matrix_issue import checked_result, load_issued, view_for
from master_network import Inputs, predictions
from scipy.stats import rankdata
from stage_formal_inputs import EVENT, formal_calendar
from train_cutoff_candidates import calendars


def check_label_bounds(days, y, meta):
    b = meta['bounds']; splits = {'fit': (b['first_train'], b['fit_end'])}
    if 'first_valid' in b:
        splits['validation'] = (b['first_valid'], b['valid_end'])
    checks = []
    for t, h in enumerate([CFG['price_horizon'], CFG['rank_exit']]):
        valid = np.isfinite(y[:, :, t]); covered = np.zeros(len(days), bool)
        for name, (first, cutoff) in splits.items():
            inside = (days >= first) & (days <= cutoff); covered |= inside
            signals = np.flatnonzero(inside & valid.any(axis=1)); expected = next(c for c in meta['counts'] if c['task'] == PLAN['tasks'][t] and c['split'] == name)
            if not len(signals) or signals[-1]+h >= len(days) or days[signals[-1]+h] > cutoff:
                raise ValueError('future training or validation answer')
            n = int(valid[signals].sum()); last = str(days[signals[-1]+h])
            if (n, len(signals), str(days[signals[-1]]), last) != (expected['rows'], expected['dates'], expected['last_signal'], expected['last_answer']):
                raise ValueError('published sample counts or endpoint differ from actual training array')
            checks.append(dict(split=name, task=PLAN['tasks'][t], rows=n, last_answer=last, cutoff=cutoff))
        if np.any(valid[~covered]): raise ValueError('label outside the authorized splits')
    return checks


def audit_fold(fold):
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    final = fold == 'cutoff'; root = FINAL if final else STORE; folder = root/fold
    meta = json.loads((folder/'fit-meta.json').read_bytes()); b = meta['bounds']
    with np.load(checked(folder/'fit.npz', meta['fit_sha256']), allow_pickle=False) as z:
        bounds = check_label_bounds(z['days'], z['y'], meta)
    if final:
        inv = inventory(); calendar = formal_calendar(); bridge = [r['day'] for r in read(inv, 'calendar-bridge.json')['rows']]
        assert bridge[-1] == calendar[0]; days = bridge[:-1]+calendar; _, train_days, train_pool, _ = calendars()
        def roster(d): return d, main_names(basket(read(inv, 'pcf-'+d.replace('-', '')+'.json'), d))
        extras = [v['new'] for v in EVENT['reviews']] + ['2026-10-19']
    else:
        days, snapshots, missing, _ = input_sources(); assert not missing
        train_days = [d for d in days if d <= b['fit_end']]; train_pool, _ = monthly_members(train_days, snapshots)
        calendar = [d for d in days if d.startswith(fold+'-')]; extras = []
        def roster(d):
            stamp, names = snapshots[prev_month(d)]; assert stamp < d
            return stamp, names

    # Re-estimate the scaler with only the eligible fit-period roster and raw bars through its cutoff.
    train = from_roster(train_days, {d: train_pool[d[:7]] for d in train_days if d[:7] in train_pool})
    cube, eligible = features(train); mu, sd, last, n = scaler(train, cube, eligible, b['fit_end'])
    assert (last, n) == (meta['scaler_last_signal'], meta['scaler_rows'])
    if final:
        saved = json.loads((folder/'scaler.json').read_bytes()); np.testing.assert_array_equal(mu, saved['mean']); np.testing.assert_array_equal(sd, saved['scale'])
    del train, cube, eligible
    view, sym, _, _ = view_for(root, fold); seeds = []
    for seed in PLAN['seeds']:
        key = f'full-s{seed}'; issued, receipt = load_issued(folder/'issued', key); models = []
        for t in PLAN['tasks']:
            p, m = checked_result(root, fold, 'full', seed, t); assert receipt['weights'][t] == m['weights_sha256']
            model = model_for('full', seed, torch.device('cpu')); model.load_state_dict(torch.load(p, weights_only=True, map_location='cpu')); models.append(model.eval())
        seeds.append((models, issued))
    merged, m = load_issued(folder/'issued','full-ensemble'); probes = []
    for d in sorted({calendar[0], calendar[len(calendar)//2], calendar[-2], *extras}):
        stamp, names = roster(d); assert d in calendar and stamp <= d
        # No post-close price, future member, or outcome table is supplied to this replay.
        q = from_roster(days[:days.index(d)+1], {d:names}); x, active = features(q)
        small = Inputs(q.days, standardized(x,mu,sd), active, CFG['sequence']); i = len(q.days)-1
        j = list(view.days).index(d); a, matrix = small.day(i); ref, original = view.day(j)
        np.testing.assert_array_equal(q.symbols[a], sym[ref]); torch.testing.assert_close(matrix,original,rtol=0,atol=0)
        items=[]
        for models, issued in seeds:
            replay = pd.DataFrame(predictions(small,i,models,q.stock[:,:,3],q.symbols,CFG)); expect = issued.loc[issued.date.eq(d),replay.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(replay,expect,check_exact=True); items.append(replay)
        day = items[0][['date','symbol','close_yuan']].copy()
        day['predicted_close_t5_yuan'] = np.mean([r.predicted_close_t5_yuan for r in items],axis=0)
        day['rank_score'] = np.mean([(r.rank_score.rank(method='average')-.5)/len(r) for r in items],axis=0)
        day['rank_position'] = positions(day,'rank_score')
        pd.testing.assert_frame_equal(day,merged.loc[merged.date.eq(d)].reset_index(drop=True),check_exact=True)
        probes.append(dict(signal=d, roster_date=stamp, names=len(day), seeds=len(seeds), changed_prices=0, changed_scores=0, changed_positions=0))
    return dict(fold=fold, forecast_sha256=m['sha256'], scaler_last_signal=last, labels=bounds, probes=probes)


def check_fusion():
    from formal_market import parent
    seal=json.loads((EFINAL/'forecasts-seal.json').read_bytes()); weights=EFINAL/'weights-seal.json'
    if digest(weights)!=seal['weights']: raise ValueError('unknown frozen weights')
    merged, _=load_issued(FINAL/'cutoff'/'issued','full-ensemble')
    sm,sp=parent('signals_run','signals_manifest'); tree=checked(sp/'issued.csv.gz', sm['private_files']['issued.csv.gz'])
    if digest(tree)!=seal['tree_issues']: raise ValueError('tree issue prior differs')
    orig=pd.read_csv(tree,float_precision='round_trip'); actual=pd.read_csv(checked(FINAL/'issued.csv.gz',seal['issued_sha256']),float_precision='round_trip')
    pd.testing.assert_frame_equal(orig,actual[orig.columns],check_exact=True)
    pd.testing.assert_frame_equal(actual[['date','symbol']],merged[['date','symbol']],check_exact=True)
    np.testing.assert_array_equal(actual.master_yuan,merged.predicted_close_t5_yuan);np.testing.assert_array_equal(actual.master_score,merged.rank_score)
    np.testing.assert_array_equal(actual.fusion_yuan,(orig.lightgbm_yuan+merged.predicted_close_t5_yuan)/2)
    for _,g in actual.groupby('date',sort=False):
        t=(rankdata(g.repaired_score,method='average')-.5)/len(g);np.testing.assert_array_equal(g.fusion_score,(t+g.master_score)/2)
        for k in ('fusion','master'):
            order=np.lexsort((g.symbol.to_numpy(),-g[k+'_score'].to_numpy()));np.testing.assert_array_equal(g[k+'_rank'].to_numpy()[order],np.arange(1,len(g)+1))
    return dict(rows=len(actual),dates=actual.date.nunique(),mean_price_and_rank_verified=True,original_tree_columns_unchanged=True,forecasts_seal_sha256=digest(EFINAL/'forecasts-seal.json'))


def run(folds):
    results = [audit_fold(str(f)) for f in folds]
    dest = EFINAL if folds==['cutoff'] else EVID
    if dest==EVID and set(folds) != set(map(str, PLAN['years'])): return results
    extras={'fusion':check_fusion()} if dest==EFINAL else {}
    atom(dest/'asof-audit.json',dict(status='success',folds=results,**extras)); return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['history','cutoff','2022','2023','2024']); a=p.parse_args()
    for row in run([str(y) for y in PLAN['years']] if a.stage=='history' else [a.stage]):
        print(row['fold'], 'exactly reproduced', sum(p['names'] for p in row['probes']), 'stock-days over', len(row['probes']), 'closes and five seeds', flush=True)
