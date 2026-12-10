"""D40: two historical MASTER fits and full-coverage blind issuance in 2024. CPU only."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from account_common import ROOT, recorded, sha, write_json
from build_lightgbm_labels import checked, save
from development_panel import FEATURES
from fetch_model_history import BASE, C
from master_checks import coverage, evaluate, issue, shock
from master_data import CFG, archived, features, history, scaling, standardized, training_targets, truths
from master_network import Inputs, fit_task
from train_cutoff_candidates import CFG as PARENTS, CODE as PARENT_CODE

CONFIG = 'configs/master-history-v1.json'
CODE = list(dict.fromkeys([CONFIG, 'configs/master-macos-env-v1.txt', 'scripts/run_master_history.py', 'scripts/master_network.py',
                          'scripts/master_data.py', 'scripts/master_checks.py', 'scripts/development_eval.py',
                          'scripts/benchmark_master_a800.py', 'third_party/master/master_core.py', 'third_party/master/LICENSE',
                          'third_party/master/README.md', 'tests/test_master_history.py', *PARENT_CODE]))


def run(rid):
    with recorded(rid, CODE, '2024 historical MASTER acceptance only; two frozen CPU models; no trading or formal-period scoring') as (out, local, m, log):
        checked(ROOT/'third_party/master/master_core.py', CFG['core_sha256']); checked(ROOT/'third_party/master/LICENSE', CFG['license_sha256'])
        if [CFG[k] for k in ('price_horizon', 'rank_entry', 'rank_exit')] != list(C['targets'].values()) or FEATURES[16:] != ['mkt_ret1','mkt_ret5','mkt_ret20','mkt_vol20']:
            raise ValueError('target or market feature order drift')
        torch.set_num_threads(CFG['cpu_pilot']['threads']); torch.use_deterministic_algorithms(True)
        m.update(years=[2024], seed=CFG['seed'], device='CPU', profile='cpu_pilot', upstream_commit=CFG['upstream_commit'],
                 versions={'torch':str(torch.__version__), 'numpy':np.__version__, 'pandas':pd.__version__},
                 parents={k:PARENTS[k] for k in ('panel_run','panel_manifest','history_run','history_manifest','labels_run')},
                 raw_archive_sha256=BASE['archive_sha256'], formal_runs_opened=[], account_returns_generated=0)
        quotes = history(); cube, mask = features(quotes); repaired, keys = archived(quotes, cube, mask)
        log(f'All {len(keys):,} archived date/symbols and their 20 current factors reproduce exactly.')
        mean, sd, scale_end, scale_rows = scaling(quotes.days, cube, mask)
        y, splits = training_targets(quotes, repaired); save(pd.DataFrame(splits), out/'split.csv')
        norm = standardized(cube, mean, sd); stop = len(y)
        train = Inputs(quotes.days[:stop], norm[:stop], mask[:stop], CFG['sequence'])
        write_json(local/'scaler.json', dict(features=FEATURES, mean=mean.tolist(), scale=sd.tolist(), signal_end=scale_end, rows=scale_rows))
        # Minimal private timing input: no raw prices, names, 2024 quotes or OOS outcomes.
        keep = train.eligible.any(axis=0); pack = local/'a800-fit-input.npz'
        np.savez_compressed(pack, days=train.days, x=train.x[:,keep], eligible=train.eligible[:,keep], y=y[:,keep],
                            config_sha256=sha(ROOT/CONFIG))
        log('Fit and early stopping can see arrays only through '+str(train.days[-1])+'.')
        models=[]; curves=[]; best={}; weights={}
        for j, task in enumerate(('price','ranking')):
            path = local/(task+'.pt'); model, epoch, curve = fit_task(train, y[:,:,j], CFG, task, path, log)
            models.append(model); curves.extend(curve); best[task]=epoch; weights[task]=sha(path)
        save(pd.DataFrame(curves), out/'training.csv')
        m.update(best_validation_epoch=best, weights_sealed_before_test=weights,
                 parameters_per_model=sum(p.numel() for p in models[0].parameters()), scaler_sha256=sha(local/'scaler.json'),
                 timing_pack_sha256=sha(pack), timing_pack_last_day=str(train.days[-1]))
        write_json(out/'manifest.json', m)
        view = Inputs(quotes.days, norm, mask, CFG['sequence'])
        predicted = issue(view, models, quotes.stock[:,:,3], quotes.symbols, CFG['first_test'], CFG['last_test'])
        path = local/'issued.csv.gz'
        predicted.to_csv(path, index=False, float_format='%.17g', compression={'method':'gzip','compresslevel':3,'mtime':0})
        m['predictions_sealed_before_test_scoring']=sha(path); write_json(out/'manifest.json', m)
        issued = pd.read_csv(path, float_precision='round_trip'); pd.testing.assert_frame_equal(issued,predicted,check_exact=True)
        k = keys[keys.date.between(CFG['first_test'],CFG['last_test'])]; checks=coverage(issued,k)
        first = issued[issued.date.eq(CFG['showcase_date'])].sort_values('rank_position').head(3)
        save(first,local/'sample.csv')  # real quotes: never publish the private example as open data
        test = (quotes.days >= CFG['first_test']) & (quotes.days <= CFG['last_test'])
        checks['stock_days_with_missing_lag_factors'] = sum(int((~np.isfinite(cube[i-CFG['sequence']+1:i+1, mask[i]])).any(axis=(0,2)).sum()) for i in np.flatnonzero(test))
        log(f'Sealed {len(issued):,} forecasts. Rebuilding after three independent future quote shocks.')
        checks['raw_future_shocks']=[shock(quotes,cube,mask,issued,models,mean,sd,d) for d in CFG['audit_asof']]
        # Only here is the holdout scored; it is never sent to fit_task/split_dates.
        actual = truths(quotes,repaired,CFG['first_test'],CFG['last_test'])
        scores, tail = evaluate(issued,actual); save(scores,out/'scores.csv'); checks.update(tail)
        checked(path,m['predictions_sealed_before_test_scoring'])
        for task,digest in weights.items(): checked(local/(task+'.pt'),digest)
        write_json(out/'checks.json',checks); log('Complete: no missing issues, unchanged earlier forecasts and verified boundaries. No trade simulator was run.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-id',required=True); run(p.parse_args().run_id)
