"""Correct the historical LightGBM input of the post-period 25:75 blend, preserving prior ledgers."""
import argparse
from collections import defaultdict
from copy import copy

import numpy as np
import pandas as pd

from a3_listing_event import corroborated_listing
from account_common import ROOT, recorded
from build_lightgbm_labels import checked, save, sealed
from check_development_account import verify_tables
from run_development_account import summarize
from run_portfolio_ablation import CFG, CODE, load_inputs
from validate_rank_risk_history import (FACTOR_PACK, MODEL_RUN, RUN_ID as OLD, YEARS, decision_inputs,
                                        load_factors, load_scores, market_regime, pct, run_one)

MODELS = ('lgb_mom75', 'lgb_mom75_bearhalf')


def run(run_id):
    with recorded(run_id, [*CODE, 'scripts/check_rank_blend_history.py','scripts/validate_rank_risk_history.py'],
                  'Six historical accounts correcting the LightGBM ranking version of the retrospective blend') as (out,local,meta,log):
        parent, market, listing, halts = load_inputs()
        listing = corroborated_listing(market, listing, CFG['listing_event'])
        old, old_hash = sealed(OLD)
        panel_meta, panel_hash = sealed(MODEL_RUN.name)
        checked(FACTOR_PACK, panel_meta['private_sha256'][FACTOR_PACK.name])
        for year in YEARS:
            fn = f'issued/{year}.csv.gz'
            checked(MODEL_RUN/fn, panel_meta['private_sha256'][fn])
        previous = pd.read_csv(checked(ROOT/'evidence'/OLD/'comparison.csv',old['public_files']['comparison.csv']))
        original = load_scores(load_factors())
        path = ROOT/'private_runs'/CFG['parent']/'issued.csv.gz'
        repaired = pd.read_csv(checked(path,parent['private_files'][path.name]), float_precision='round_trip',
                               usecols=['date','symbol','close','repaired_labels','momentum20'])
        keys = ['date','symbol']
        frame = original.merge(repaired, on=keys, validate='one_to_one', suffixes=('','_repaired'))
        assert len(original)==len(frame)==len(repaired)
        np.testing.assert_allclose(frame.close,frame.close_repaired,atol=1e-9,rtol=0)
        np.testing.assert_allclose(frame.momentum_pct,pct(frame,'momentum20'),atol=0,rtol=0)
        new_pct = pct(frame,'repaired_labels')
        original_blend = frame.lgb_mom75.copy()
        frame['lgb_mom75'] = 0.75*frame.momentum_pct + 0.25*new_pct
        save(frame[keys+['lgb_mom75']],local/'issued.csv.gz')
        changed = frame.lgb_pct.ne(new_pct)
        meta.update(parent_manifest=CFG['parent_manifest'], original_manifest=old_hash, panel_manifest=panel_hash,
                    score_input_sha256=parent['private_files'][path.name], old_model_column='lightgbm__rank_score',
                    new_model_column='repaired_labels', models=MODELS, frozen_tree_seed=parent['seed'],
                    execution='prefunded', fits=0, stock_days=len(frame), changed_tree_percentiles=int(changed.sum()),
                    changed_blend_scores=int(original_blend.ne(frame.lgb_mom75).sum()))
        view = copy(market)
        view.info = decision_inputs(frame)
        regime = market_regime(view)
        metrics, tables = [], defaultdict(list)
        for year in YEARS:
            for model in MODELS:
                book = run_one(view,year,model,listing,halts,regime)
                metrics.append(dict(year=year,model=model,**summarize(book)))
                for key, rows in book.items():
                    if rows:
                        tables[key].append(pd.DataFrame(rows).assign(year=year,model=model))
        stats = pd.DataFrame(metrics)
        saved = {}
        for key, parts in tables.items():
            path = local/(key+'.csv.gz')
            save(pd.concat(parts,ignore_index=True),path)
            saved[key] = pd.read_csv(path,float_precision='round_trip')
        audits = verify_tables(*(saved[k] for k in ('days','orders','positions','equities')),stats,prefunded=True)
        assert len(audits)==6 and max(r['max_nav_difference_cent'] for r in audits)==0
        save(pd.DataFrame(audits),out/'reconciliation.csv')
        # Retain original rows for the three controls whose inputs never used LightGBM.
        controls = previous[~previous.model.isin(MODELS)].copy()
        controls['source_run'] = OLD
        pooled = pd.concat([controls,stats.assign(source_run=run_id)],ignore_index=True).sort_values(['year','model'])
        assert len(pooled)==15 and not pooled.duplicated(['year','model']).any()
        save(pooled,out/'comparison.csv')
        meta.update(reconciliation=audits, unchanged_control_accounts=len(controls))
        log('Reconciled six corrected accounts; reused nine original control accounts and preserved the old comparison.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    run(p.parse_args().run_id)
