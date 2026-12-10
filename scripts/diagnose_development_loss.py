"""Separate ranking on actual decision days from the cash cost of already executed trades."""
import argparse
import json
import math
import subprocess
import sys

import pandas as pd

from account_common import AC, RAW, ROOT, recorded, sha
from plot_development import BLUE, INK, LINE, MUTED, RUST, TEAL, Fig

CFG = 'configs/loss-audit-v1.json'
C = json.loads((ROOT / CFG).read_bytes())
SOURCES = [CFG, 'scripts/diagnose_development_loss.py', 'scripts/plot_development.py',
           'scripts/render_event_png.cjs', 'scripts/run_tdx_intake.py', 'scripts/fetch_tdx_intake.py',
           'tests/test_development_loss.py']
YEARS, MODEL, FEES = C['years'], C['model'], C['fees_cent']


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f'checksum mismatch: {path.name}')
    return path


def assess_picks(ordered, outcomes, k, min_names):
    """Rank first, then join outcomes. The eligible pool is already fixed at signal close."""
    kept = ordered[['symbol', 'score']].copy()
    if kept.symbol.duplicated().any() or len(kept) < k or not kept.score.is_monotonic_decreasing:
        raise ValueError('invalid frozen order')
    kept['pool_rank'] = range(1, len(kept) + 1)
    rows = kept.merge(outcomes, on='symbol', how='left', validate='one_to_one', sort=False)
    if not rows.rank_status.isin(['scored', 'missing_quote', 'outside_window']).all():
        raise ValueError('missing or unexpected outcome status')
    good = rows.rank_status.eq('scored')
    if not good.equals(rows.rank_y.notna()):
        raise ValueError('outcome contradicts its status')
    top = rows.pool_rank.le(k)
    top_pct = 100 * rows.loc[top, 'rank_y'].mean()
    pool_pct = 100 * rows.rank_y.mean()
    scored = rows.loc[good, ['score', 'rank_y']]
    ic = float('nan')
    if len(scored) >= min_names and scored.nunique().min() > 1:
        ic = scored.score.rank().corr(scored.rank_y.rank())
    return rows, dict(pool_issued=len(rows), pool_scored=int(good.sum()), top_issued=int(top.sum()),
                      top_scored=int((top & good).sum()), missing_quote=int(rows.rank_status.eq('missing_quote').sum()),
                      outside_window=int(rows.rank_status.eq('outside_window').sum()),
                      top_move_pct=top_pct, pool_move_pct=pool_pct, top_minus_pool_pp=top_pct-pool_pct, rank_ic=ic)


def fixed_trades(days, orders, initial):
    d = days.sort_values('date').set_index('date').copy()
    if (d.index.has_duplicates or d.nav_cent.iloc[0] != initial or not orders.date.isin(d.index).all()
            or not d.nav_cent.eq(d.cash_cent + d.stock_cent + d.receivable_cent).all()):
        raise ValueError('account date or cash identity mismatch')
    charges = orders[FEES]
    if (not all(pd.api.types.is_integer_dtype(col) for col in charges.dtypes) or (charges < 0).any().any()
            or charges.loc[orders.filled.eq(0)].ne(0).any().any()):
        raise ValueError('invalid charges, including a possible fee on a rejected order')
    d['daily_fees_cent'] = charges.sum(axis=1).groupby(orders.date).sum().reindex(d.index, fill_value=0)
    d['refunded_cash_cent'] = d.daily_fees_cent.cumsum()
    d['fixed_trades_no_cost_cent'] = d.cash_cent + d.refunded_cash_cent + d.stock_cent + d.receivable_cent
    return d.reset_index()[['date', 'nav_cent', 'daily_fees_cent', 'refunded_cash_cent', 'fixed_trades_no_cost_cent']]


def save(frame, path):
    compression = {'method':'gzip', 'compresslevel':3, 'mtime':0} if path.suffix == '.gz' else None
    frame.to_csv(path, index=False, float_format='%.12g', compression=compression)


def plot(annual, out, rid):
    f = Fig('实验诊断  09', '亏损拆开看：选股与交易花费',
            '左：十万元账户的全年涨跌。右：前十股随后五个交易日的平均涨跌，比同一天的候选股平均高或低多少。', h=650)
    f.text(43,177,'账户收益（%）',22,INK,True); f.text(672,177,'选股差距（百分点）',22,INK,True)
    f.key(43,212,'实际扣费',TEAL); f.key(170,212,'同笔交易退回花费',BLUE); f.key(397,212,'沪深 300 全收益',RUST)
    f.key(672,212,'所有预测日 · 原候选池',BLUE); f.key(938,212,'调仓日 · 当日可选池',TEAL)
    f.line(636,242,636,538)
    spread = max(annual[['all_days_spread_pp','rebalance_spread_pp']].abs().max().max(), .01)
    lim = max(.2, math.ceil(spread * 1.08 / .2) * .2)
    for left, width, low, high, ticks, fields, fmt in (
        (109,480,-40,30,[-40,-20,0,20,30], [('net_return_pct',TEAL),('fixed_trades_return_pct',BLUE),('benchmark_pct',RUST)],'.2f'),
        (737,397,-lim,lim,[-lim,-lim/2,0,lim/2,lim], [('all_days_spread_pp',BLUE),('rebalance_spread_pp',TEAL)],'.3f')):
        x = lambda value: left + (value-low)*width/(high-low)
        for v in ticks:
            f.line(x(v),244,x(v),523,INK if v==0 else LINE,1.3 if v==0 else 1)
            f.text(x(v),545,f'{v:g}',13,MUTED,anchor='middle')
        for i, row in enumerate(annual.to_dict('records')):
            y = 273 + i*89; f.text(left-(45 if len(fields)==2 else 13),y+18,str(row['year']),16,INK,True,'end')
            for j,(field,color) in enumerate(fields):
                v, yy = row[field], y+j*22
                if not low <= v <= high: raise ValueError('figure range would clip evidence')
                f.rect(min(x(0),x(v)),yy-8,max(.7,abs(x(v)-x(0))),8,color)
                f.text(x(v)+(5 if v>=0 else -5),yy+2,format(v,'+'+fmt),14,color,True,'start' if v>=0 else 'end')
    f.line(42,564,1198,564); f.text(43,590,'退回花费：原股数、交易日期不变，多出的现金闲置。右图用未复权开盘价，不含股息、费用，不是账户的年度收益。',15,MUTED)
    f.text(43,624,f'{rid}  |  2022、2023、2024 各自独立  |  完整 LightGBM；右图按有五日答案的信号日等权。',14,MUTED)
    (out/'loss-diagnosis.svg').write_text('\n'.join([*f.svg, '</g>', '</svg>'])+'\n')


def run(rid, png):
    with recorded(rid, SOURCES, C['scope']) as (out, private, manifest, log):
        roles = ['forecasts','signals','data','account','check']
        roots = {k:ROOT/'evidence'/C[k] for k in roles}; priv = {k:ROOT/'private_runs'/C[k] for k in roles}
        meta = {k:json.loads((roots[k]/'manifest.json').read_bytes()) for k in roles}
        hashes = {k:sha(roots[k]/'manifest.json') for k in roles}
        if (any(m['status']!='success' for m in meta.values()) or meta['account']['input_manifest'] != hashes['data']
                or meta['account']['parent_signals'] != hashes['signals'] or meta['signals']['parent_manifest_sha256'] != hashes['forecasts']
                or meta['check']['account_manifest'] != hashes['account'] or YEARS!=AC['years'] or C['k']!=AC['slots']):
            raise ValueError('inputs are not the verified development experiment')
        manifest.update(inputs={k:{'run':C[k],'manifest_sha256':hashes[k]} for k in roles},pandas=pd.__version__,parameters=C)
        def table(role, name, key, cols=None, local=False):
            path = (priv if local else roots)[role]/name
            return pd.read_csv(checked(path,meta[role][key][name]), usecols=cols)
        src = json.loads(checked(roots['data']/'sources.json',meta['data']['public_files']['sources.json']).read_bytes())
        schedule = table('signals','schedule.csv','public_outputs')
        base = table('forecasts','rank-by-year.csv','public_sha256').query('model == @MODEL').set_index('year')
        ref = table('account','comparison.csv','public_files').query('model == @MODEL').set_index('year')
        checks = table('check','reconciliation.csv','public_files').query('model == @MODEL').set_index('year')
        def ledger(name): return table('account',name+'.csv.gz','private_files',local=True).query('model == @MODEL')
        decisions, days, orders = ledger('decisions'), ledger('days'), ledger('orders')
        weekly, annual, scored_rows, cash_path = [], [], [], []; initial = AC['initial_cent']
        for y in YEARS:
            issued = table('signals',f'{y}-ranked-signals.csv.gz','private_outputs',local=True).query('model == @MODEL')
            targets = table('forecasts',f'issued/{y}.csv.gz','private_sha256',
                           ['date','symbol','entry_date','rank_date','rank_y','rank_status'],local=True)
            cal = schedule[schedule.year.eq(y)]; decisions_y = decisions[decisions.year.eq(y)]
            if set(cal.signal_date)!=set(issued.signal_date) or set(cal.signal_date)!=set(decisions_y.signal_date) or not cal.signal_date.is_unique:
                raise ValueError('decision date coverage')
            truth_by_day = {dt:g for dt,g in targets[targets.date.isin(cal.signal_date)].groupby('date')}
            for dt,nxt,eligible in cal[['signal_date','next_open_date','eligible']].itertuples(index=False,name=None):
                name = f'pcf-{dt}.json'; info = json.loads(checked(RAW/name,src[name]['sha256']).read_bytes())['data']
                if info['secondDate'] != dt: raise ValueError('basket date mismatch')
                members = {x['stockCode'] for x in info['stockResponseList']}
                sig = issued[issued.signal_date.eq(dt)].sort_values('rank'); ordered = sig[sig.symbol.str[2:].isin(members)]
                dec = decisions_y[decisions_y.signal_date.eq(dt)]
                if (not sig.next_open_date.eq(nxt).all() or sig['rank'].tolist()!=list(range(1,eligible+1))
                        or not dec.execution_date.eq(nxt).all() or not dec.eligible_count.eq(len(ordered)).all()):
                    raise ValueError('dated candidate pool disagrees with account')
                truth = truth_by_day[dt]; sc = truth[truth.rank_status.eq('scored')]
                if not (sc.entry_date.eq(nxt) & sc.rank_date.gt(nxt) & sc.rank_date.le(f'{y}-12-31')).all():
                    raise ValueError('invalid realized horizon')
                joined, vals = assess_picks(ordered,truth[['symbol','rank_status','rank_y']],C['k'],C['min_names_ic'])
                rank_map = joined.set_index('symbol').pool_rank
                if not dec.symbol.map(rank_map).fillna(0).eq(dec['rank'].fillna(0)).all(): raise ValueError('frozen decision ranks disagree')
                scored_rows.append(joined.assign(signal_date=dt,next_open=nxt)); weekly.append(dict(year=y,signal_date=dt,**vals))
            week = pd.DataFrame([r for r in weekly if r['year']==y]); year_days = days[days.year.eq(y)]
            path = fixed_trades(year_days,orders[orders.year.eq(y)],initial); cash_path.append(path.assign(year=y)); last = path.iloc[-1]
            net, before, fee = int(last.nav_cent), int(last.fixed_trades_no_cost_cent), int(last.refunded_cash_cent)
            if (net!=checks.loc[y,'final_cent'] or fee!=checks.loc[y,'frictions_cent'] or fee!=round(ref.loc[y,'frictions_yuan']*100)
                    or before!=net+fee or len(path)!=checks.loc[y,'days'] or checks.loc[y,'max_nav_difference_cent']!=0):
                raise ValueError('fixed-trade cash does not reconcile to the independent account check')
            annual.append(dict(year=y,decisions=len(week),scored_decisions=week.top_minus_pool_pp.count(),top_observed=week.top_scored.sum(),
                               pool_missing_quote=week.missing_quote.sum(),pool_outside_year=week.outside_window.sum(),
                               rebalance_spread_pp=week.top_minus_pool_pp.mean(),rebalance_rank_ic=week.rank_ic.mean(),
                               all_days_spread_pp=base.loc[y,'mean_daily_top_minus_pool_pp'],all_days_rank_ic=base.loc[y,'mean_rank_ic'],
                               net_yuan=net/100,fees_yuan=fee/100,fixed_trades_no_cost_yuan=before/100,
                               net_return_pct=100*(net-initial)/initial,fixed_trades_return_pct=100*(before-initial)/initial,
                               benchmark_pct=ref.loc[y,'benchmark_pct'],net_excess_pp=ref.loc[y,'excess_pp']))
            log(f'{y}: {len(week)} decisions; scored {week.top_minus_pool_pp.count()}; exact end cash and charges matched')
        annual = pd.DataFrame(annual)
        save(pd.DataFrame(weekly),out/'rebalance-days.csv'); save(pd.concat(cash_path),out/'fixed-trades-daily.csv')
        save(pd.concat(scored_rows),private/'scored-candidates.csv.gz'); save(annual,out/'annual.csv'); plot(annual,out,rid)
        with (out/'tests.log').open('w') as f:
            subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_development_loss.py','-v'],
                           cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        if png:
            subprocess.run(['node',str(ROOT/'scripts/render_event_png.cjs'),str(out/'loss-diagnosis.svg'),str(out/'loss-diagnosis.png')],check=True)
        log('Saved ranked-candidate audit, coverage, fixed-trade trajectories, annual metrics and figure. No new trade or refit.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--run-id',required=True); ap.add_argument('--png',action='store_true')
    args = ap.parse_args(); run(args.run_id,args.png)
