"""Independently reconcile a saved D11 run. Print only aggregate checks, not prices."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from fetch_tdx_intake import ROOT, sha


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out=parser.parse_args().run.resolve()
    manifest=json.loads((out/'manifest.json').read_text())
    require(manifest['exit']==0 and manifest['status']=='success','Incomplete original run')
    for name,digest in manifest['outputs_sha256'].items():
        require(sha(out/name)==digest,'Published artifact changed: '+name)
    private=ROOT/'private_runs'/manifest['run_id']
    quotes_path=private/'unchanged_predictions.csv'
    require(sha(quotes_path)==manifest['results']['private_predictions_sha256'],'Prediction file changed')
    require(sha(private/'source.patch')==manifest['source_patch_sha256'],'Original code patch changed')
    config=json.loads((ROOT/'configs'/'tdx-intake-v1.json').read_text())
    epochs={str(y):json.loads((ROOT/'data'/'raw'/'tdx'/config['snapshot']/f'calendar-{y}.json').read_text())['rows'] for y in config['historical_years']}
    ordinal={row['day']:(year,i) for year,rows in epochs.items() for i,row in enumerate(rows)}
    n=Counter(); ae=defaultdict(Decimal); relative=defaultdict(Decimal); seen=set()
    for r in read(quotes_path):
        symbol=r['symbol']; day=r['signal']; target=r['target']; key=symbol,day
        require(key not in seen and symbol in config['stocks'] and day in ordinal,'Unexpected signal')
        seen.add(key); year,i=ordinal[day]; n[year,'issued']+=1; state=r['status']; n[year,state]+=1
        if state=='outside_window':
            require(not target and not r['actual_yuan'] and i+5>=len(epochs[year]),'Invalid boundary censoring')
            continue
        require(target in ordinal and ordinal[target]==(year,i+5),'Target is not the fifth session of the same historical year')
        if state=='no_target_quote':
            require(not r['actual_yuan'],'Missing target has a price'); continue
        require(state=='scored','Unexpected prediction status')
        pred=Decimal(r['predicted_yuan']); diff=abs(Decimal(r['actual_yuan'])-pred)
        ae[year]+=diff; relative[year]+=diff*100/pred
    summaries=read(out/'baseline_by_year.csv'); tol=Decimal('0.00000051')
    for r in summaries:
        yr=r['year']; count=n[yr,'scored']
        for name in ('issued','scored','outside_window','no_target_quote'):
            require(int(r[name])==n[yr,name],f'{yr}: {name} mismatch')
        if count:
            require(abs(Decimal(r['mae_yuan'])-ae[yr]/count)<tol,yr+': MAE mismatch')
            require(abs(Decimal(r['mean_abs_pct_of_signal'])-relative[yr]/count)<tol,yr+': relative error mismatch')
    print(json.dumps({'run':manifest['run_id'],'status':'pass','issued':len(seen),
                      'scored':sum(n[y,'scored'] for y in epochs),'historical_years':sorted(epochs),
                      'checks':'file hashes, unique signals, five-session targets, yearly boundaries, decimal error reconciliation'},ensure_ascii=False))


if __name__=='__main__':
    main()
