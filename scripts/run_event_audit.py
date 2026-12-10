"""D13-D15: verified event traces, no investment-period performance calculations."""
import argparse
import datetime as dt
import difflib
import importlib.metadata
import platform
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

from audit_event_data import benchmark, event_documents, jload, require, reviews
from event_ledger import Account, Dividend, main_board_band
from fetch_event_sources import CFG, materialize
from fetch_tdx_intake import CFG as TDX, ROOT, cal_query, sha
from plot_event_audit import draw
from run_tdx_intake import checked_days, now, write_csv, write_json
from tdx_daily import binary_bars
from verify_event_ledger import reconcile


SOURCES = ['configs/event-audit-v1.json', 'configs/tdx-intake-v1.json', 'scripts/fetch_event_sources.py',
           'scripts/fetch_tdx_intake.py', 'scripts/tdx_daily.py', 'scripts/run_tdx_intake.py',
           'scripts/plot_tdx_intake.py', 'scripts/event_ledger.py', 'scripts/audit_event_data.py',
           'scripts/verify_event_ledger.py', 'scripts/plot_event_audit.py', 'scripts/run_event_audit.py',
           'scripts/verify_tdx_intake.py', 'tests/test_events.py', 'tests/test_tdx_intake.py', 'requirements-event-audit.txt']


def table(path, rows):
    write_csv(path, rows, list(rows[0]))


def tracked(path, expected, manifest):
    digest = sha(path)
    require(digest == expected, 'changed input: ' + path.name)
    info = path.stat()
    manifest['inputs'][path.relative_to(ROOT).as_posix()] = dict(sha256=digest, bytes=info.st_size,
        local_file_time=dt.datetime.fromtimestamp(info.st_mtime, dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds'))
    return path


def audit(conf, out, private, m):
    raw = materialize(conf)
    for name, source in conf['files'].items():
        path = tracked(raw / name, source[0], m)
        m['inputs'][path.relative_to(ROOT).as_posix()]['url'] = source[1]
    t = jload(TDX)
    d11 = jload(ROOT/'evidence/intake-20261128-a/manifest.json')
    local = ROOT/'data/raw/tdx'/t['snapshot']
    cal24 = local/'calendar-2024.json'
    track24 = tracked(cal24, d11['input_sha256'][cal24.relative_to(ROOT).as_posix()], m)
    development = checked_days(jload(track24), cal_query(t, 2024), '2024-01-01', '2024-12-31')
    loa, hia = conf['period']
    cal = jload(tracked(ROOT/t['investment_calendar_file'], t['investment_calendar_sha256'], m))['calendar']
    sql = f"SELECT date AS day FROM ts_trade_day_calendar AS OF '{t['calendar_commit']}' WHERE exchange='SSE' AND date BETWEEN '{loa}' AND '{hia}' AND is_open='1' ORDER BY date"
    formal = checked_days(cal, sql, loa, hia)
    event_documents(raw, conf)
    spot, whole = reviews(conf, raw, formal)
    table(out/'membership_cases.csv', spot); table(out/'membership_batches.csv', whole)
    require(all(r['agree'] for r in spot), 'pre-registered membership case disagreement')
    b = benchmark(jload(raw/'H00300.json'), formal)
    table(out/'benchmark_coverage.csv', [b])
    archive = tracked(local/'hsjday.zip', t['archive_sha256'], m)
    with ZipFile(archive) as z:
        members = {n.replace('\\', '/').lower(): n for n in z.namelist()}
        bars = {s: {d: v for d, v in binary_bars(z.read(members['sh/lday/'+s+'.day'])).items() if d in development}
                for s in ('sh600036', 'sh601211')}
    m['price_limit_snapshot_rows'] = len(jload(raw/'case-limits.json')['rows'])
    m['fill_price_limit_method'] = 'dated rule reconstruction only for the two ordinary non-ex Shanghai sessions'
    f, traces, orders = conf['fee_fixture'], [], []

    def account():
        return Account(f['initial_cent'], Decimal(f['commission']), f['minimum_cent'], Decimal(f['transfer']))

    def previous(day):
        i = development.index(day)
        require(i > 0, 'insufficient order history')
        return development[i-1]

    def fill(a, case, sym, day):
        prev = previous(day)
        q = bars[sym][day]
        # No t-day close, high, low or aggregate daily volume is used to decide a fill.
        limits = main_board_band(bars[sym][prev].close)
        record = a.order('buy', sym, 100, prev, day, q.open, limits, 'trading')
        require(record['filled'] == 100, 'historical buy did not execute')
        orders.append(dict(case=case, **record))

    def trace(a, case, sym, day, stage, rule):
        n = a.qty.get(sym, 0)
        traces.append(dict(case=case, date=day, stage=stage, symbol=sym, shares=n, cash_cent=a.cash,
                           receivable_cent=a.receivable, market_cent=n*a.last_mark[sym], nav_cent=a.nav(), mark_rule=rule))

    v = conf['dividend']; sym = v['symbol']; a = account()
    event = Dividend(sym, v['record'], v['ex'], v['pay'], Decimal(v['yuan_per_share']))
    fill(a, 'dividend', sym, event.record)
    a.mark_close(sym, bars[sym][event.record].close); a.register(event, event.record)
    trace(a, 'dividend', sym, event.record, 'registered_close', 'unadjusted_close')
    a.accrue(event, event.ex); a.mark_close(sym, bars[sym][event.ex].close)
    trace(a, 'dividend', sym, event.ex, 'ex_close_before_settlement', 'unadjusted_close')
    a.pay(event, event.pay)
    trace(a, 'dividend', sym, event.pay, 'after_settlement', 'unadjusted_close')

    h = conf['halt']; sym = h['symbol']; a = account(); buy_day = previous(h['start'])
    fill(a, 'halt', sym, buy_day)
    a.mark_close(sym, bars[sym][buy_day].close); trace(a, 'halt', sym, buy_day, 'bought_close', 'unadjusted_close')
    halted = [day for day in development if h['start'] <= day < h['resume']]
    for day in halted:
        if day == h['start']:
            orders.append(dict(case='halt', **a.order('sell', sym, 100, buy_day, day, None, None, 'suspended')))
        row = bars[sym].get(day)
        require(row is None or row.status() == 'no_turnover', 'apparent trading on documented halt')
        a.mark_close(sym, None, suspended=True); trace(a, 'halt', sym, day, 'halted_close', 'last_traded_close')
    day = h['resume']; require(bars[sym][day].status() == 'usable', 'no usable quote on resumption')
    a.mark_close(sym, bars[sym][day].close); trace(a, 'halt', sym, day, 'resumed_close', 'unadjusted_close')
    table(private/'orders.csv', orders); table(private/'ledger.csv', traces)
    control = reconcile(private, raw, conf)
    table(out/'reconciliation.csv', control)
    public = [dict(case='dividend', initial_yuan='100000.00', bought=100, sell_requested=0, sell_filled=0,
                   dividend_yuan=Decimal(traces[1]['receivable_cent'])/100, fees_yuan=Decimal(orders[0]['commission_cent']+orders[0]['transfer_cent'])/100,
                   halt_sessions=0, unpaid_after_settlement_cent=traces[2]['receivable_cent']),
              dict(case='halt', initial_yuan='100000.00', bought=100, sell_requested=100, sell_filled=orders[-1]['filled'],
                   dividend_yuan=0, fees_yuan=Decimal(orders[1]['commission_cent']+orders[1]['transfer_cent'])/100,
                   halt_sessions=len(halted), unpaid_after_settlement_cent=0)]
    table(out/'case_summary.csv', public)
    draw(out)
    m['results'] = dict(spot_checks=len(spot), spot_agree=sum(r['agree'] for r in spot),
                        all_change_actions=sum(r['in_agree']+r['out_agree'] for r in whole), benchmark_days=b['matched'],
                        orders=len(orders), filled_orders=sum(bool(r['filled']) for r in orders), rejected_orders=sum(not r['filled'] for r in orders),
                        halt_sessions=len(halted), ledger_rows=len(traces), reconciled_rows=sum(r['stages'] for r in control),
                        max_cash_nav_discrepancy_cent=max(r['max_diff_cent'] for r in control))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run-id', required=True); rid = p.parse_args().run_id
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,62}', rid): p.error('bad run ID')
    out, private = ROOT/'evidence'/rid, ROOT/'private_runs'/rid
    if out.exists() or private.exists(): p.error('run ID already used')
    out.mkdir(parents=True); private.mkdir(parents=True)
    conf = jload(CFG)
    m = dict(run_id=rid, start=now(), status='running', cpu_or_gpu='CPU', seed=None, python=platform.python_version(),
             platform=platform.system(), pypdf=importlib.metadata.version('pypdf'), command=f'python scripts/run_event_audit.py --run-id {rid}',
             inputs={}, sources={s: sha(ROOT/s) for s in SOURCES}, code_version='SHA-256 source manifest + full source patch (no Git checkout)',
             scope='2024 two independent accounts; formal period basket / benchmark coverage only; no performance')
    patch = ''.join(line for s in SOURCES for line in difflib.unified_diff([], (ROOT/s).read_text().splitlines(True), fromfile='/dev/null', tofile='b/'+s))
    (private/'source.patch').write_text(patch); write_json(out/'manifest.json', m)
    try:
        require(m['pypdf'] == conf['pypdf'], 'wrong pypdf version')
        audit(conf, out, private, m)
        test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out/'tests.log').write_text(test.stdout); require(test.returncode == 0, 'unit test failure; see tests.log')
        m['status'], m['exit'] = 'success', 0; log = str(m['results']); print(log)
    except Exception as e:
        log = f'{type(e).__name__}: {e}'; m.update(status='failed', exit=1, error=log); raise
    finally:
        (out/'run.log').write_text(log+'\n'); m['end'] = now()
        m['private_sha256'] = {p.name: sha(p) for p in private.iterdir()}
        m['public_sha256'] = {p.name: sha(p) for p in out.iterdir() if p.name != 'manifest.json'}
        write_json(out/'manifest.json', m)


if __name__ == '__main__':
    main()
