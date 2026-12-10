"""Independent archived-price/SciPy rank audit; ten-session block uncertainty on the frozen full ensemble."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from account_common import ROOT
from build_lightgbm_labels import checked, sealed
from issue_formal import format_file
from master_matrix_data import EVID, PLAN, STORE
from master_matrix_issue import load_issued
from train_cutoff_candidates import CFG, historical_targets


def block_interval(numer,denom,seed=20261129,block=10,reps=2000):
    a=np.asarray(numer); b=np.asarray(denom); n=len(a); assert n>=block and n==len(b) and np.all(b>0)
    starts=np.random.default_rng(seed).integers(n,size=(reps,int(np.ceil(n/block)))); idx=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]; estimates=a[idx].sum(axis=1)/b[idx].sum(axis=1)
    return np.quantile(estimates,[.025,.975]).tolist()


def audit(years,partial=False,ensembles_only=False):
    pr=CFG['panel_run'];pm,ph=sealed(pr);assert ph==CFG['panel_manifest']; repair,_,_=historical_targets(); rows=[]
    for y in years:
        folder=STORE/str(y)/'issued'; pred,stamp=load_issued(folder,'full-ensemble'); name='issued/'+str(y)+'.csv.gz'; p=ROOT/'private_runs'/pr/name
        # The development manifest stores private paths relative to the run directory.
        arch=checked(p,pm['private_sha256'][name]); price=pd.read_csv(arch,usecols=['date','symbol','future_close','price_status'],float_precision='round_trip')
        f=pred.merge(price,validate='one_to_one',on=['date','symbol'],how='outer',indicator=True); assert f._merge.eq('both').all();f=f.drop(columns='_merge')
        g=f[f.price_status.eq('scored')].copy(); g['model_err']=(g.predicted_close_t5_yuan-g.future_close).abs();g['base_err']=(g.close_yuan-g.future_close).abs();g['improvement']=g.base_err-g.model_err
        dif=g.groupby('date').improvement.agg(['sum','count']);diff_ci=block_interval(dif['sum'],dif['count']);end=f.date.max(); rank=repair[repair.date.between(f.date.min(),end)&repair.exit.le(end)&repair.gross.notna()][['date','symbol','gross']]
        r=f.merge(rank,on=['date','symbol'],validate='one_to_one'); ic=np.array([spearmanr(d.rank_score,d.gross).statistic for _,d in r.groupby('date') if len(d)>=10 and d.rank_score.nunique()>1 and d.gross.nunique()>1]);ic_ci=block_interval(ic,np.ones(len(ic))); assert np.isfinite(ic).all()
        rows.append(dict(year=y,forecast_sha256=stamp['sha256'],issued=len(f),price_scored=len(g),rank_scored=len(r),rank_days=len(ic),mae_yuan=g.model_err.mean(),unchanged_mae_yuan=g.base_err.mean(),improvement_yuan=g.improvement.mean(),improvement_95_low=diff_ci[0],improvement_95_high=diff_ci[1],mean_daily_rank_ic=ic.mean(),rank_ic_95_low=ic_ci[0],rank_ic_95_high=ic_ci[1]))
    d=pd.DataFrame(rows); path=EVID/('2024-opening-audit.csv' if partial else 'full-ensemble-audit.csv'); format_file(d,path)
    if not partial and not ensembles_only:
        score=pd.read_csv(EVID/'history-scores.csv'); common=score[score.seed.eq('ensemble')&score.variant.eq('full')].merge(d,on='year',suffixes=('_original','_audit')); cols=['issued','price_scored','rank_scored','rank_days','mae_yuan','unchanged_mae_yuan','mean_daily_rank_ic']
        for c in cols: np.testing.assert_allclose(common[c+'_original'],common[c+'_audit'],rtol=0,atol=1e-12)
        effects=[]
        for (y,s),r in score.groupby(['year','seed']):
            r=r.set_index('variant');assert set(r.index)==set(PLAN['variants'])
            for c in ['mae_yuan','mean_daily_rank_ic']:
                a=r[c];effects.append(dict(year=y,seed=s,metric=c,market_given_peers=a.full-a.no_market,peers_given_market=a.full-a.no_peers,interaction=a.full-a.no_market-a.no_peers+a.neither))
        format_file(pd.DataFrame(effects),EVID/'paired-ablation-effects.csv')
    print(d.drop(columns='forecast_sha256').to_string(index=False))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__); modes=a.add_mutually_exclusive_group();modes.add_argument('--first-completed-year',action='store_true');modes.add_argument('--ensembles-only',action='store_true'); flags=a.parse_args(); audit([2024] if flags.first_completed_year else PLAN['years'],flags.first_completed_year,flags.ensembles_only)
