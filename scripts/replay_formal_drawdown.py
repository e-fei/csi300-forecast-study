"""Trace the original formal LightGBM account from its maximum drawdown to its sealed orders."""
import argparse
from html import escape
import json

import numpy as np
import pandas as pd

from account_common import ROOT, recorded
from build_lightgbm_labels import checked, save, sealed
from plot_development import Fig, INK, MUTED, TEAL, RUST, LINE

ACCOUNT = 'formal-ledger-20261129-a'
PANEL = 'formal-panel-20261129-a'
MODEL = 'repaired'
FEES = ['commission_cent', 'transfer_cent', 'stamp_cent', 'slippage_cent', 'dividend_tax_cent']
DECISION = {'keep':'保留', 'add':'新入选', 'rank_exit':'排名退出', 'ineligible_exit':'资格退出'}
REASONS = {'filled':'全部成交', 'no_prior_slot':'收盘无可用仓位', 'no_prior_cash':'收盘可用现金不足',
           'below_one_lot':'不足一手', 'unchanged':'股数不变', 'reserved':'已预留'}


def load_book():
    meta, digest = sealed(ACCOUNT)
    def read(name):
        path = ROOT/'private_runs'/ACCOUNT/name
        frame = pd.read_csv(checked(path, meta['private_files'][name]), float_precision='round_trip')
        return frame.loc[frame.model.eq(MODEL)].copy()
    book = {k:read(k+'.csv.gz') for k in ('days','orders','positions','equities','decisions')}
    ref = read('comparison-sealed.csv').iloc[0]
    pm, phash = sealed(PANEL)
    assert meta['signals_parent'] == phash
    path = ROOT/'private_runs'/PANEL/'issued.csv.gz'
    pred = pd.read_csv(checked(path, pm['private_files'][path.name]),
                       usecols=['date','symbol','repaired_rank','repaired_score','close'], float_precision='round_trip')
    book['decisions'] = book['decisions'].merge(pred.rename(columns={'date':'signal_date'}), on=['signal_date','symbol'],
                                               how='left', validate='one_to_one')
    ranked = book['decisions'].loc[book['decisions']['rank'].notna()]
    assert ranked.repaired_rank.eq(ranked['rank']).all() and np.allclose(ranked.close*100, ranked.close_cent)
    return book, ref, digest, phash


def attribution(book, start, end):
    def within(frame):
        return frame.loc[frame.date.gt(start) & frame.date.le(end)]
    positions = book['positions']
    start_value = positions[positions.date.eq(start)].set_index('symbol').market_cent
    end_value = positions[positions.date.eq(end)].set_index('symbol').market_cent
    orders = within(book['orders'])
    buy = orders.loc[orders.side.eq('buy')].groupby('symbol').gross_cent.sum()
    sell = orders.loc[orders.side.eq('sell')].groupby('symbol').gross_cent.sum()
    fees = orders.groupby('symbol')[FEES].sum().sum(axis=1)
    equity = within(book['equities']).groupby('symbol')[['cash_cent','due_cent']].sum().sum(axis=1)
    parts = dict(start_cent=start_value, end_cent=end_value, bought_cent=buy, sold_cent=sell,
                 fees_cent=fees, equity_income_cent=equity)
    detail = pd.DataFrame(parts).fillna(0).astype('int64')
    detail['pnl_cent'] = (detail.end_cent-detail.start_cent+detail.sold_cent-detail.bought_cent
                          +detail.equity_income_cent-detail.fees_cent)
    nav = book['days'].set_index('date').nav_cent
    assert detail.pnl_cent.sum() == nav[end]-nav[start]
    return detail.sort_values(['pnl_cent','symbol']).rename_axis('symbol').reset_index()


def money(cents):
    return f'{cents/100:,.2f}'


def figure(days, peak, trough, focus, trade_days):
    f = Fig('原始 V1 · LightGBM 排名账户', '最大回撤发生在哪一段？',
            '从 2025-10-10 的 10 万元起步，至 2026-10-23 收盘。阴影标出最大回撤区间。', 525)
    series = days.nav_cent / 1e6
    lo, hi = np.floor(series.min()*5)/5, np.ceil(series.max()*5)/5
    x = lambda d: 100+1040*days.index.get_loc(d)/(len(days)-1)
    y = lambda v: 345-145*(v-lo)/(hi-lo)
    f.rect(x(peak),178,x(trough)-x(peak),174,'#eef5f3')
    f.text(46,164,'收盘资产（万元）',15,MUTED)
    for tick in np.linspace(lo,hi,4):
        f.line(100,y(tick),1140,y(tick),LINE); f.text(91,y(tick)+4,f'{tick:.2f}',13,MUTED,anchor='end')
    f.poly([(x(d),y(v)) for d,v in series.items()],TEAL,2.5)
    for d,label,dy in [(peak,'峰值',-12),(trough,'谷值',22),(focus,'调仓复盘',-14)]:
        f.dots(x(d),y(series[d]),RUST,4.4)
        f.text(x(d)+6,y(series[d])+dy,f'{label} {series[d]:.3f}',14,INK,True)
    for d in (days.index[0],focus,trough,days.index[-1]):
        f.text(x(d),390,d,13,MUTED,anchor='middle')
    f.text(43,444,f'从 {peak} 收盘至 {trough} 收盘，损失 {money(days.loc[peak,"nav_cent"]-days.loc[trough,"nav_cent"])} 元。',18,INK,True)
    f.text(43,485,'每日资产含现金、持仓及应收权益，已扣佣金、滑点、过户费、印花税与适用的红利税。',15,MUTED)
    end = ['</g>','</svg>']
    plain = '\n'.join([*f.svg,*end])
    for d in trade_days:
        f.svg.append(f'<a href="#d-{d}" aria-label="查看 {d} 的调仓"><title>{d} 调仓</title>')
        f.dots(x(d),y(series[d]),TEAL,3)
        f.svg.append('</a>')
    return plain, '\n'.join([*f.svg,*end])


def table(rows, names):
    return (pd.DataFrame(rows, columns=names).fillna('—').to_html(index=False, border=0, escape=True))


def details(book, days, date, previous, attribution_day):
    orders = book['orders'].loc[book['orders'].date.eq(date)]
    decisions = book['decisions'].loc[book['decisions'].execution_date.eq(date)]
    merged = decisions.merge(orders.drop(columns=['rank']), on=['signal_date','symbol'], how='left',
                             validate='one_to_one', suffixes=('','_fill'))
    assert merged.signal_date.eq(previous).all() and merged.date.notna().sum() == len(orders)
    order_rows = []
    for r in merged.sort_values('rank').itertuples():
        state = r.reason if pd.notna(r.reason) else (r.reservation if pd.notna(r.reservation) else r.state)
        order_rows.append([r.symbol, int(r.repaired_rank) if pd.notna(r.repaired_rank) else None,
                           f'{r.repaired_score:.5f}' if pd.notna(r.repaired_score) else None, DECISION[r.selection],
                           r.held, r.target, int(r.requested) if pd.notna(r.requested) else 0,
                           {'buy':'买','sell':'卖'}.get(r.side,'—'), int(r.filled) if pd.notna(r.filled) else 0,
                           money(r.open_cent) if pd.notna(r.open_cent) and r.open_cent>0 else None,
                           REASONS.get(state,state), money(r.cash_after_cent) if pd.notna(r.cash_after_cent) else None])
    after = days.loc[date]
    before = days.loc[previous]
    delta = after.nav_cent-before.nav_cent
    heads = ['股票','收盘排名','模型分数','选择','原持股','目标股','委托股','方向','成交股','开盘价（元）','执行结果','逐单后现金（元）']
    position_rows = [[r.symbol,money(r.start_cent),money(r.end_cent),money(r.bought_cent),money(r.sold_cent),
                      money(r.equity_income_cent),money(r.fees_cent),money(r.pnl_cent)] for r in attribution_day.itertuples()]
    return (f'<section id="d-{date}"><h2>{previous} 收盘选股 → {date} 开盘执行</h2>'
            f'<p>开盘前按上日结余 {money(before.cash_cent)} 元预留资金。收盘现金 {money(after.cash_cent)} 元，'
            f'持仓 {money(after.stock_cent)} 元，应收 {money(after.receivable_cent)} 元，合计 {money(after.nav_cent)} 元。'
            f'当日资产变化 {money(delta)} 元（{100*delta/before.nav_cent:+.2f}%）。</p>'
            f'<h3>信号与委托</h3>{table(order_rows,heads)}<h3>当日损益归因（元）</h3>'
            + table(position_rows,['股票','前收市值','当日市值','买入金额','卖出金额','新增权益','费用','净损益'])+'</section>')


def run(run_id):
    sources = ['scripts/replay_formal_drawdown.py','scripts/plot_development.py','scripts/build_lightgbm_labels.py']
    with recorded(run_id, sources, 'Read-only trace of the prespecified formal primary account') as (out, local, meta, log):
        book, ref, digest, phash = load_book()
        days = book['days'].set_index('date', verify_integrity=True)
        assert days.index.is_monotonic_increasing
        nav = days.nav_cent
        drawdown = 1-nav/nav.cummax()
        trough = drawdown.idxmax()
        high = nav.loc[:trough].max()
        peak = nav.loc[:trough][nav.loc[:trough].eq(high)].index[-1]
        later = nav.loc[trough:][nav.loc[trough:].ge(high)]
        recovered = None if later.empty else later.index[0]
        assert (peak,trough) == (ref.peak,ref.trough) and abs(100*drawdown.max()-ref.max_dd_pct)<1e-8
        assert recovered == (None if pd.isna(ref.recovered) else ref.recovered)
        assert (days.cash_cent+days.stock_cent+days.receivable_cent).equals(nav)
        interval = attribution(book,peak,trough)
        save(interval, local/'peak-to-trough-attribution.csv')
        trades = book['orders']
        trade_days = sorted(set(trades.loc[trades.date.gt(peak)&trades.date.le(trough)&trades.filled.gt(0),'date']))
        focus = nav.pct_change().loc[trade_days].idxmin()
        svg, interactive_svg = figure(days,peak,trough,focus,trade_days)
        (out/'drawdown.svg').write_text(svg+'\n')
        sections = []
        for d in trade_days:
            prev = days.index[days.index.get_loc(d)-1]
            sections.append(details(book,days,d,prev,attribution(book,prev,d)))
        options = ''.join(f'<option value="d-{d}"{" selected" if d==focus else ""}>{d}</option>' for d in trade_days)
        page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LightGBM 正式主账户回撤回放</title><style>
*{{box-sizing:border-box}} body{{max-width:1280px;margin:auto;padding:20px;color:#183944;font:16px/1.6 system-ui,sans-serif}}
svg{{width:100%;height:auto}} table{{border-collapse:collapse;font-size:14px;width:100%;white-space:nowrap}}
th,td{{text-align:right;padding:5px 8px;border-bottom:1px solid #dde6e4}} th{{background:#edf5f3}}
section{{overflow-x:auto}}select{{font:inherit}} h2{{font-size:23px}} h3{{font-size:17px}} </style>
<h1>LightGBM 正式主账户回撤回放</h1>{interactive_svg}
<p>点曲线上的调仓点，或选择成交日。默认显示回撤区间内有成交且当日跌幅最大的日期。</p>
<label>成交日 <select>{options}</select></label>{''.join(sections)}
<script>
const picker=document.querySelector('select'), sections=[...document.querySelectorAll('section')];
function display(){{const id=location.hash.slice(1);picker.value=sections.some(s=>s.id===id)?id:'d-{focus}';
sections.forEach(s=>s.hidden=s.id!==picker.value);}}
picker.onchange=()=>{{location.hash=picker.value;}}; onhashchange=display;display();
</script></html>'''
        (local/'replay.html').write_text(page)
        prev = days.index[days.index.get_loc(focus)-1]
        focus_orders = trades[trades.date.eq(focus)]
        result = dict(model=MODEL, peak=peak, peak_yuan=nav[peak]/100, trough=trough, trough_yuan=nav[trough]/100,
                      max_dd_pct=100*drawdown.max(), recovered=recovered, net_loss_yuan=(high-nav[trough])/100,
                      fees_yuan=interval.fees_cent.sum()/100, trade_dates=len(trade_days), focus_signal=prev,
                      focus_execution=focus, focus_net_yuan=(nav[focus]-nav[prev])/100,
                      focus_net_pct=100*(nav[focus]/nav[prev]-1), focus_orders=len(focus_orders),
                      focus_fees_yuan=focus_orders[FEES].to_numpy().sum()/100,
                      largest_loss_symbol=interval.iloc[0].symbol, largest_loss_yuan=interval.iloc[0].pnl_cent/100)
        save(pd.DataFrame([result]),out/'summary.csv')
        meta.update(ledger_manifest=digest, predictions_manifest=phash, formal_period=[nav.index[0],nav.index[-1]],
                    years=[2025,2026], independent_pnl_difference_cent=0, traced_execution_dates=trade_days,
                    traced_orders=int(trades.date.isin(trade_days).sum()))
        log(f'{peak} through {trough}; all {len(trade_days)} execution dates and the full drawdown reconcile to the cent.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    run(parser.parse_args().run_id)
