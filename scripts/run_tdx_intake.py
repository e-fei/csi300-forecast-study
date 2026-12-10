"""Audit pinned local inputs; formal-period prices never enter the baseline."""
import argparse
import csv
import datetime as dt
import difflib
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from fetch_tdx_intake import ROOT, CFG, cal_query, sha
from plot_tdx_intake import plot
from tdx_daily import binary_bars, course_bars, coverage, unchanged


SOURCE = ('configs/tdx-intake-v1.json','scripts/fetch_tdx_intake.py','scripts/tdx_daily.py',
          'scripts/run_tdx_intake.py','scripts/plot_tdx_intake.py','tests/test_tdx_intake.py')


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)+'\n',encoding='utf-8')


def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def checked_days(doc, sql, lo, hi):
    if doc.get('query_execution_status') != 'Success' or doc['sql_query'] != sql:
        raise ValueError('Unverified calendar response')
    days = [r['day'] for r in doc['rows']]
    if (not days or days != sorted(set(days)) or any(not lo <= d <= hi or
            dt.date.fromisoformat(d).weekday() >= 5 for d in days)):
        raise ValueError('Invalid or duplicate calendar day')
    return days


def read_inputs(c, m):
    raw=ROOT/'data'/'raw'/'tdx'/c['snapshot']
    def track(path, expected=None):
        digest=sha(path)
        if expected and expected != digest:
            raise ValueError(f'Input SHA-256 mismatch: {path.name}')
        m['input_sha256'][str(path.relative_to(ROOT))]=digest
        return path
    archive=track(raw/'hsjday.zip',c['archive_sha256'])
    course=course_bars(track(ROOT/c['course_file'],c['course_sha256']).read_bytes(),c['course_index'])
    windows={}
    for yr in c['historical_years']:
        lo,hi=f'{yr}-01-01',f'{yr}-12-31'
        if hi >= c['research_cutoff']: raise ValueError('History crosses research cutoff')
        doc=json.loads(track(raw/f'calendar-{yr}.json').read_bytes())
        windows[str(yr)]=(lo,hi,checked_days(doc,cal_query(c,yr),lo,hi))
    lo,hi=c['investment']
    doc=json.loads(track(ROOT/c['investment_calendar_file'],c['investment_calendar_sha256']).read_bytes())['calendar']
    sql=(f"SELECT date AS day FROM ts_trade_day_calendar AS OF '{c['calendar_commit']}' WHERE exchange='SSE' "
         f"AND date BETWEEN '{lo}' AND '{hi}' AND is_open='1' ORDER BY date")
    windows['investment']=(lo,hi,checked_days(doc,sql,lo,hi))
    series={}; meta=[]
    with ZipFile(archive) as z:
        member_map={}
        for name in z.namelist():
            key=name.replace('\\','/').lower()
            if key in member_map: raise ValueError('Duplicate archive member: '+key)
            member_map[key]=name
        m['archive_members']=len(member_map)
        m['direct_h00300_member']=any(key.rsplit('/',1)[-1] in ('shh00300.day','szh00300.day','h00300.day') for key in member_map)
        for s in [*c['stocks'],c['price_index'],c['course_index']]:
            key=f'{s[:2]}/lday/{s}.day'
            blob=z.read(member_map[key]); bars=binary_bars(blob); series[s]=bars
            meta.append(dict(symbol=s,member=key,first=min(bars),last=max(bars),n=len(bars),
                             sha256=hashlib.sha256(blob).hexdigest()))
    return windows,series,course,meta


def audit(c, m, out, private):
    windows,series,course,meta=read_inputs(c,m)
    write_csv(out/'member_inventory.csv',meta,list(meta[0]))
    observed=[]; exceptions=[]; controls=[]
    for s in [*c['stocks'],c['price_index']]:
        for w,(lo,hi,days) in windows.items():
            ct,issues=coverage(series[s],days,lo,hi)
            observed.append(dict(symbol=s,window=w,**ct))
            exceptions.extend(dict(symbol=s,window=w,date=d,reason=k) for d,k in issues)
    for w,(lo,hi,days) in windows.items():
        reference=set(days); a=course; b=series[c['course_index']]
        both=reference & a.keys() & b.keys()
        same=sum((a[d].open,a[d].high,a[d].low,a[d].close)==(b[d].open,b[d].high,b[d].low,b[d].close) for d in both)
        controls.append(dict(window=w,sessions=len(days),course_days_on_calendar=len(reference & a.keys()),
                             zip_index_days_on_calendar=len(reference & b.keys()),common_days=len(both),same_ohlc_to_cent=same,
                             course_extra=sum(lo<=d<=hi and d not in reference for d in a),
                             zip_index_extra=sum(lo<=d<=hi and d not in reference for d in b)))
    write_csv(out/'coverage.csv',observed,list(observed[0]))
    write_csv(out/'exceptions.csv',exceptions,('symbol','window','date','reason'))
    write_csv(out/'index_format_crosscheck.csv',controls,list(controls[0]))
    # Only the three historical calendar slices can supply baseline labels or prices.
    peryear=[]
    with (private/'unchanged_predictions.csv').open('w',encoding='utf-8',newline='') as fp:
        writer=csv.writer(fp); writer.writerow(('symbol','signal','target','predicted_yuan','actual_yuan','status'))
        for year in c['historical_years']:
            days=windows[str(year)][2]; counts=Counter(); abs_cent=0; rel_sum=0.0
            for s in c['stocks']:
                for day,target,pred,truth,state in unchanged(series[s],days,c['price_horizon_sessions']):
                    counts[state]+=1
                    writer.writerow((s,day,target or '',f'{pred/100:.2f}',f'{truth/100:.2f}' if truth is not None else '',state))
                    if state=='scored':
                        abs_cent+=abs(truth-pred); rel_sum+=abs(truth-pred)/pred
            n=counts['scored']
            peryear.append(dict(year=year,issued=sum(counts.values()),scored=n,no_target_quote=counts['no_target_quote'],
                                outside_window=counts['outside_window'],mae_yuan=round(abs_cent/(100*n),6) if n else '',
                                mean_abs_pct_of_signal=round(rel_sum*100/n,6) if n else ''))
    write_csv(out/'baseline_by_year.csv',peryear,list(peryear[0]))
    plot(out)
    inv=[r for r in observed if r['window']=='investment' and r['symbol'] in c['stocks']]
    m['results']=dict(equities=len(inv),investment_sessions=len(windows['investment'][2]),
                      investment_stock_days={k:sum(r[k] for r in inv) for k in ('sessions','usable','missing','invalid','no_turnover','off_calendar')},
                      baseline_scored=sum(r['scored'] for r in peryear),index_method='price only',
                      private_predictions_sha256=sha(private/'unchanged_predictions.csv'))


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-id',required=True)
    rid=p.parse_args().run_id
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}',rid): p.error('Invalid run ID')
    out=ROOT/'evidence'/rid; private=ROOT/'private_runs'/rid
    if out.exists() or private.exists(): p.error('Run ID already used; choose a new one')
    out.mkdir(parents=True); private.mkdir(parents=True); c=json.loads(CFG.read_text())
    m=dict(run_id=rid,start=now(),status='running',cpu_or_gpu='CPU',random_seed=None,platform=platform.system(),
           python=platform.python_version(),command=f'python3 scripts/run_tdx_intake.py --run-id {rid}',
           scope='data intake + ten-stock historical unchanged price; no investment returns',
           source_sha256={f:sha(ROOT/f) for f in SOURCE},input_sha256={},source_page=c['source_page'],
           archive_url=c['archive_url'],historical_years=c['historical_years'],formal_coverage_only=c['investment'])
    # This project started without a git repo; save an applyable, code-only snapshot.
    patch=''.join(line for f in SOURCE for line in difflib.unified_diff([], (ROOT/f).read_text().splitlines(keepends=True),fromfile='/dev/null',tofile='b/'+f))
    (private/'source.patch').write_text(patch); m['source_patch_sha256']=sha(private/'source.patch')
    write_json(out/'manifest.json',m)
    try:
        audit(c,m,out,private); m.update(status='success',exit=0)
        log=json.dumps(m['results'],ensure_ascii=False,sort_keys=True); print(log)
    except Exception as e:
        log=f'{type(e).__name__}: {e}'; m.update(status='failed',exit=1,error=log); raise
    finally:
        (out/'run.log').write_text(log+'\n',encoding='utf-8'); m['end']=now()
        m['outputs_sha256']={f.name:sha(f) for f in sorted(out.iterdir()) if f.name!='manifest.json'}
        write_json(out/'manifest.json',m)


if __name__ == '__main__':
    main()
