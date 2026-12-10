"""Explain when the last top-k place depends on the tie breaker. Use unrounded model outputs."""
import argparse
import difflib
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from fetch_model_history import C, ROOT, sha
from plot_development import BLUE, GRAY, INK, MUTED, TEAL, Fig
from run_tdx_intake import now, write_json


def boundary(scores,k):
    n=len(scores)
    if n<k or not np.isfinite(scores).all(): raise ValueError('not enough finite predictions')
    val=np.partition(scores,n-k)[n-k]; ahead=int((scores>val).sum()); tied=int((scores==val).sum()); slots=k-ahead
    return dict(issued=n,distinct_scores=len(np.unique(scores)),names_at_cutoff=tied,remaining_slots=slots,
                split_tie=int(tied>slots),selected_by_tiebreak=slots if tied>slots else 0)


def draw(out,parent,rows):
    f=Fig('图 06   /   名单可解释性','第十个名额，有多少天是由代码顺序决定的？','把未四舍五入的分数从高到低排：如果第十名与第十一名完全相同，就需要用预先设定的代码顺序打破并列。',560)
    f.text(42,180,'跨过第十名的并列天数 / 当年发名单的天数',21,INK,True)
    for i,(model,title,col) in enumerate([('momentum20','20 日动量',GRAY),('lightgbm','完整 LightGBM',TEAL),('without_market','去掉大盘指标',BLUE)]): f.key(48+i*235,218,title,col)
    for i,yr in enumerate(C['validation_years']):
        x=43+i*407; f.text(x,268,str(yr),21,INK,True)
        for j,(model,col) in enumerate([('momentum20',GRAY),('lightgbm',TEAL),('without_market',BLUE)]):
            r=rows[(rows.model==model)&(rows.year==yr)].iloc[0]; y=299+48*j
            f.rect(x,y,190,10,'#e1e5e7'); f.rect(x,y,190*r.boundary_days/r.days,10,col)
            f.text(x+202,y+10,f'{r.boundary_days} / {r.days} 天',16,col,True)
    f.text(43,461,'并列只看是否改变前十成员；若一整组同分股票全部都能进入前十，不算作边界并列。',16,MUTED)
    f.end(out/'ties.svg',parent,'先排完整候选池再取前十，没有未来行情也会发名单。此图解释挑选过程，不判断同分者谁会赚钱。')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('parent'); ap.add_argument('--run-id',required=True); a=ap.parse_args()
    if not all(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}',v) for v in (a.parent,a.run_id)): ap.error('invalid run id')
    src=ROOT/'evidence'/a.parent; raw=ROOT/'private_runs'/a.parent; out=src.with_name(a.run_id); private=raw.with_name(a.run_id)
    if out.exists() or private.exists(): ap.error('new run id required')
    out.mkdir(); private.mkdir(); proc=json.loads((src/'manifest.json').read_bytes()); files=['scripts/selection_ties.py','scripts/plot_development.py','tests/test_selection_ties.py']
    m=dict(run_id=a.run_id,parent=a.parent,parent_manifest_sha256=sha(src/'manifest.json'),start=now(),device='CPU',rng=None,
           command=f'python scripts/selection_ties.py {a.parent} --run-id {a.run_id}',source_sha256={p:sha(ROOT/p) for p in files})
    (private/'source.patch').write_text(''.join(l for p in files for l in difflib.unified_diff([], (ROOT/p).read_text().splitlines(keepends=True),fromfile='/dev/null',tofile='b/'+p)))
    try:
        def pinned(rel):
            if sha(raw/rel)!=proc['private_sha256'][rel]: raise ValueError('changed parent input')
            return raw/rel
        with np.load(pinned('factor-panel.npz'),allow_pickle=False) as data:
            X,features,date=(data[k] for k in ('X','features','date'))
        chunks=[]
        for yr in C['validation_years']:
            in_year=np.char.startswith(date,str(yr)); x=X[in_year]; days=date[in_year]; by_day=pd.Series(days).groupby(days).indices
            for model in ('momentum20','lightgbm','without_market'):
                if model=='momentum20': scores=x[:,list(features).index('ret20')]
                else:
                    l=lgb.Booster(model_file=str(pinned(f'models/{yr}-rank-{model}.txt')))
                    scores=l.predict(x[:,pd.Index(features).get_indexer(l.feature_name())],num_threads=C['threads'])
                chunks.extend(dict(year=yr,date=d,model=model,**boundary(scores[idx],C['top_k'])) for d,idx in by_day.items())
        daily=pd.DataFrame(chunks); daily.to_csv(out/'daily.csv',index=False)
        rows=daily.groupby(['year','model']).agg(days=('date','size'),boundary_days=('split_tie','sum'),
                  median_distinct_scores=('distinct_scores','median'),median_candidates=('issued','median'),
                  total_selected_by_tiebreak=('selected_by_tiebreak','sum')).reset_index(); rows['boundary_pct']=100*rows.boundary_days/rows.days
        rows.to_csv(out/'by-year.csv',index=False); draw(out,a.parent,rows); print(rows.to_string(index=False))
        m.update(status='success',exit=0)
    except Exception as e: m.update(status='failed',exit=1,error=repr(e)); raise
    finally:
        m['end']=now(); m['outputs']={p.name:sha(p) for p in out.iterdir()}; m['code_snapshot_sha256']=sha(private/'source.patch'); write_json(out/'manifest.json',m)


if __name__=='__main__': main()
