"""Fetch D11 official daily bars and pinned calendar data into ignored local storage."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'configs' / 'tdx-intake-v1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def cal_query(conf, year):
    return (f"SELECT date AS day FROM ts_trade_day_calendar AS OF '{conf['calendar_commit']}' "
            f"WHERE exchange='SSE' AND date BETWEEN '{year}-01-01' AND '{year}-12-31' "
            "AND is_open='1' ORDER BY date")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--fetch', action='store_true', help='download missing inputs; never replace the pinned snapshot')
    args = args.parse_args()
    c = json.loads(CFG.read_text())
    d = ROOT / 'data' / 'raw' / 'tdx' / c['snapshot']
    d.mkdir(parents=True, exist_ok=True)
    zip_file = d / 'hsjday.zip'
    if not zip_file.exists() and args.fetch:
        temp = zip_file.with_suffix('.zip.part')
        subprocess.run(['curl','-fsSL','--connect-timeout','10','--max-time','360','-H',
                        'If-Match: ' + c['archive_etag'], '-o', str(temp), c['archive_url']], check=True)
        if sha(temp) != c['archive_sha256']:
            raise ValueError('Archive changed; retain the old licensed package or register a new snapshot')
        temp.replace(zip_file)
    if not zip_file.exists() or zip_file.stat().st_size != c['archive_bytes'] or sha(zip_file) != c['archive_sha256']:
        raise ValueError('Official package missing or does not match registered SHA-256; do not mix snapshots')
    print('Archive SHA-256 verified.', flush=True)
    for year in c['historical_years']:
        path = d / f'calendar-{year}.json'
        if not path.exists() and args.fetch:
            blob = subprocess.check_output(['curl','-fsSLG','--retry','1','--connect-timeout','8','--max-time','35',
                                           '--data-urlencode', 'q=' + cal_query(c, year), c['calendar_api']])
            a = json.loads(blob)
            if a.get('query_execution_status') != 'Success' or a.get('sql_query') != cal_query(c, year):
                raise ValueError(f'Unexpected SQL response for {year}: {a.get("query_execution_message")}')
            path.write_bytes(blob)
        a = json.loads(path.read_bytes())
        if a.get('query_execution_status') != 'Success' or a['sql_query'] != cal_query(c, year) or not a['rows']:
            raise ValueError(f'Unexpected cached calendar for {year}')
        print(f'Calendar {year}: {len(a["rows"])} rows; SHA-256 {sha(path)}', flush=True)


if __name__ == '__main__':
    main()
