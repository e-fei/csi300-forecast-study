"""Reproduce the small, price-blind coverage audit; no dependencies beyond Python/curl."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence' / 'data-scout-20261127'
API = 'https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master'
COMMIT = '3u6lh4is4alt7ec4p8vfq74j083d7s16'
ASOF = f"AS OF '{COMMIT}'"
DATES = ('2021-01-04', '2024-01-02', '2025-10-10', '2025-12-12', '2025-12-15', '2026-06-15', '2026-10-23')
STOCKS = ('SH600000', 'SH600036', 'SH600519', 'SZ000001', 'SZ002384', 'SZ300476', 'SH601018', 'SZ000800', 'SH603806', 'SZ002180')


def in_sql(values):
    return '(' + ','.join(f"'{v}'" for v in values) + ')'


def queries():
    ts = f"{ASOF} WHERE index_code='399300.SZ' AND trade_date BETWEEN"
    membership = 'SELECT trade_date,COUNT(DISTINCT stock_code) AS members FROM ts_index_weight '
    normal = 'open>0 AND close>0 AND low>0 AND low<=open AND low<=close AND high>=open AND high>=close AND adjclose>0 AND volume>=0 AND amount>=0'
    return {
        'bars': f'SELECT tradedate,symbol,CASE WHEN {normal} THEN 1 ELSE 0 END AS ok FROM final_a_stock_eod_price {ASOF} WHERE tradedate IN {in_sql(DATES)} AND symbol IN {in_sql(STOCKS)} ORDER BY tradedate,symbol',
        'calendar': f"SELECT date AS day FROM ts_trade_day_calendar {ASOF} WHERE exchange='SSE' AND date BETWEEN '2025-10-10' AND '2026-10-23' AND is_open='1' ORDER BY date",
        'index': f"SELECT tradedate AS day FROM final_a_stock_eod_price {ASOF} WHERE symbol='SH000300' AND tradedate BETWEEN '2025-10-10' AND '2026-10-23' AND close>0 ORDER BY tradedate",
        'dec': membership + ts + " '2025-11-27' AND '2025-12-31' GROUP BY trade_date ORDER BY trade_date",
        'jun': membership + ts + " '2026-05-27' AND '2026-06-30' GROUP BY trade_date ORDER BY trade_date",
        'limits': f"SELECT tradedate,COUNT(*) AS n FROM final_a_stock_limit {ASOF} WHERE tradedate IN ('2025-10-10','2026-10-23') GROUP BY tradedate ORDER BY tradedate",
    }


def fetch(sql):
    command = ['curl', '-fsSLG', '--retry', '2', '--connect-timeout', '8', '--max-time', '65', '--data-urlencode', 'q=' + sql, API]
    value = json.loads(subprocess.check_output(command))
    if value.get('query_execution_status') != 'Success':
        raise RuntimeError(value.get('query_execution_message', 'Dolt query failed'))
    return value


def save_csv(name, columns, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def render(grid, metrics, snapshots):
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="558" viewBox="0 0 1020 558">',
         '<rect width="1020" height="558" fill="#ffffff"/><g font-family="Arial, Helvetica, sans-serif" fill="#192e36">']

    def text(x, y, label, size=15, bold=False, color='#192e36'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(str(label))}</text>')

    text(35, 46, 'A-share data coverage: a fixed-snapshot audit', 27, True)
    text(35, 74, '10 named equities, 7 dates | Dolt source of Qlib community release 2026-11-26 | No performance metrics', 15)
    for idx, date in enumerate(DATES):
        text(158 + 118 * idx, 113, date, 14, True)
    for i, stock in enumerate(STOCKS):
        y = 123 + i * 25
        text(36, y + 15, stock, 14)
        for j, date in enumerate(DATES):
            flag = grid[(date, stock)]
            color = {1: '#217561', 0: '#b85d2e', -1: '#bbc1c2'}[flag]
            s.append(f'<rect x="{157 + 118*j}" y="{y}" width="85" height="18" fill="{color}"/>')
    text(35, 394, 'Green = stored values pass basic checks; amber = invalid; gray = missing. No prices are reproduced.', 14)
    text(35, 432, f"Benchmark rows: {metrics['index_days']}   |   Open sessions: {metrics['market_days']}   |   Extra: {metrics['extra_dates'] or 'none'}", 17, True)
    text(35, 462, f"CSI 300 source snapshots: Dec 2025 {', '.join(d[-2:] for d in snapshots['dec'] if d.startswith('2025-12'))}; Jun 2026 {', '.join(d[-2:] for d in snapshots['jun'] if d.startswith('2026-06'))} (days of month).", 16)
    text(35, 492, f"Limit-price table: start-date rows {metrics['limits_start']}, end-date rows {metrics['limits_end']}. Missing does not mean unrestricted.", 16)
    text(35, 532, 'D04 / data-scout-20261127 | Coverage sample, not certification of the full panel or of BigQuant.', 13, color='#465d63')
    (OUT / 'coverage.svg').write_text('\n'.join(s + ['</g></svg>']) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true', help='Read the fixed Dolt snapshot; otherwise reproduce offline')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / 'responses.json'
    qs = queries()
    if args.refresh:
        results = {name: fetch(sql) for name, sql in qs.items()}
        raw.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    results = json.loads(raw.read_text(encoding='utf-8'))
    if any(results[k]['sql_query'] != v or results[k]['query_execution_status'] != 'Success' for k, v in qs.items()):
        raise ValueError('Cached responses do not match the configured queries')
    rows = {k: v['rows'] for k, v in results.items()}
    grid = {(d, s): -1 for d in DATES for s in STOCKS}
    for r in rows['bars']:
        k = r['tradedate'], r['symbol']
        if k not in grid or grid[k] != -1:
            raise ValueError(f'Unexpected or duplicate bar: {k}')
        grid[k] = int(r['ok'])
    cal, idx = ({r['day'] for r in rows[k]} for k in ('calendar', 'index'))
    if len(cal) != len(rows['calendar']) or len(idx) != len(rows['index']):
        raise ValueError('Duplicate session dates')
    limits = {r['tradedate']: int(r['n']) for r in rows['limits']}
    metrics = dict(sample_checked=len(grid), sample_pass=sum(x == 1 for x in grid.values()),
                   index_days=len(idx), market_days=len(cal), extra_dates=';'.join(sorted(idx-cal)),
                   missing_index_dates=';'.join(sorted(cal-idx)), limits_start=limits.get('2025-10-10', 0),
                   limits_end=limits.get('2026-10-23', 0))
    snapshots = {k: [r['trade_date'] for r in rows[k]] for k in ('dec', 'jun')}
    save_csv('coverage.csv', ['date', 'symbol', 'basic_fields_ok_1_invalid_0_missing_minus1'], ((*k, v) for k, v in grid.items()))
    save_csv('summary.csv', ['measure', 'value'], metrics.items())
    save_csv('membership_snapshots.csv', ['trade_date', 'constituents'], ((r['trade_date'], r['members']) for k in snapshots for r in rows[k]))
    render(grid, metrics, snapshots)
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == '__main__':
    main()
