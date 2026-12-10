"""Read-only second solution of the cutoff ridge normal equations; no held-out forecasts."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve

from account_common import ROOT
from build_lightgbm_labels import checked, sealed
from train_cutoff_candidates import C, CUTOFF, FEATURES, build


def check(rid):
    m,_=sealed(rid);p=ROOT/'private_runs'/rid;out=ROOT/'evidence'/rid
    for name in ('price-ridge.json','price-lightgbm.txt','ranking-lightgbm.txt'): checked(p/name,m['private_files'][name])
    table=pd.read_csv(checked(out/'training.csv',m['public_files']['training.csv'])); w=json.loads((p/'price-ridge.json').read_bytes())
    f,days=build({},lambda _:None)
    # Derive cutoffs from the last observed session and check the sample counts without using mature().
    for task,label,end,hop in [('price','price_y','price_date',5),('ranking','gross','exit',6)]:
        mask=f[end].notna() & f[end].le(CUTOFF) & f[label].notna();g=f.loc[mask];r=table[(table.task==task)&(table.model=='lightgbm')].iloc[0]
        if (len(g),g.date.max(),g[end].max())!=(r.training_rows,days[-hop-1],CUTOFF): raise ValueError('candidate cutoff/count mismatch: '+task)
        if task=='price': price=g
    x=price[FEATURES].to_numpy(dtype='float64');y=price.price_y.to_numpy();mean=x.mean(axis=0);sd=x.std(axis=0);z=(x-mean)/sd
    n=len(y);alpha=C['ridge_alpha_per_sample']*n
    gram=np.einsum('ij,ik->jk',z,z,optimize=False);rhs=np.einsum('ij,i->j',z,y-y.mean(),optimize=False)
    coef=solve(gram+alpha*np.eye(z.shape[1]),rhs,assume_a='pos',check_finite=True);intercept=y.mean()-z.mean(axis=0).dot(coef)
    if w['features']!=FEATURES or w['alpha']!=alpha or not np.isfinite([*w['coef'],w['intercept'],*w['mean'],*w['scale']]).all(): raise ValueError('invalid ridge weights/inputs')
    for a,b in [(coef,w['coef']),(intercept,w['intercept']),(mean,w['mean']),(sd,w['scale'])]: np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-13,equal_nan=False)
    return dict(ridge_train_rows=n,maximum_coefficient_difference=float(np.max(np.abs(coef-w['coef']))),intercept_difference=float(abs(w['intercept']-intercept)),formal_scores=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_id');print(json.dumps(check(p.parse_args().run_id),indent=2))
