"""Reconstruct announced CSI300 membership. The dated ETF lists are checks, not the source of changes."""
import json
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from account_common import ROOT
from audit_event_data import basket, first_page, pdf_changes, reviews
from build_lightgbm_labels import checked
from fetch_model_history import canonical_name, main_board
from stage_formal_inputs import EVENT, OLD, STORE

CONFIG = 'configs/formal-issuance-v1.json'
F = json.loads((ROOT / CONFIG).read_bytes())


def inventory():
    return json.loads(checked(STORE / 'inventory.json', F['inventory_sha256']).read_bytes())['files']


def read(inv, name):
    item = inv[name]
    return json.loads(checked(ROOT / item['file'], item['sha256']).read_bytes())


def anchor(inv):
    date = F['opening_anchor']
    doc = read(inv, 'pool-2025.json')
    row, = (r for r in doc['rows'] if r['day'] == date)
    names = json.loads(row['names'])
    if len(names) != 300 or len({canonical_name(v)[2:] for v in names}) != 300:
        raise ValueError('missing/ambiguous opening universe')
    return {v[:6] for v in names}


def verify_basket(inv, date, names):
    if names != basket(read(inv, 'pcf-' + date.replace('-', '') + '.json'), date):
        raise ValueError('published basket disagrees with reconstructed members on ' + date)


def october_change():
    inputs = {k: checked(STORE / k, v[0]) for k, v in F['october_notice'].items()}
    notice = json.loads(inputs['notice-20260909.json'].read_bytes())['data']
    att, = notice['enclosureList']
    if not (notice['id'] == 3006227 and notice['publishDate'] == '2026-09-09' and
            '自东兴证券、信达证券退市日起' in notice['content'] and att['createAt'] == '2026-10-13' and
            att['fileUrl'] == F['october_notice']['changes-20261019.xlsx'][1]):
        raise ValueError('wrong temporary-change notice/attachment vintage')
    if '自2026年10月19日起终止其股票在本所上市交易' not in inputs['cinda-delisting.html'].read_text():
        raise ValueError('effective delisting date not confirmed')
    with ZipFile(inputs['changes-20261019.xlsx']) as z:
        strings = [''.join(e.itertext()).strip() for e in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        rows = []
        for row in sheet.findall('.//{*}sheetData/{*}row'):
            data = {}
            for cell in row.findall('{*}c'):
                val = cell.findtext('{*}v'); col = re.sub(r'\d+', '', cell.attrib['r'])
                if val is not None: data[col] = strings[int(val)] if cell.get('t') == 's' else val
            rows.append(data)
    if not (rows[0].get('C') == '调出' and rows[0].get('G') == '调入'):
        raise ValueError('unknown spreadsheet layout')
    match, = (r for r in rows if r.get('A') == '000300' and r.get('B') == '沪深300')
    if (match['C'], match['E'], match['G'], match['I']) != ('601059', '-', '002294', '-'):
        raise ValueError('unexpected temporary substitution')
    return {match['C']}, {match['G']}


def apply_change(names, remove, add):
    if not remove <= names or add & names or len(remove) != len(add) or not remove:
        raise ValueError('invalid announced substitution')
    return (names - remove) | add


def members(days, inv, *, full=False):
    if not days or days[0] != F['cutoff'] or list(days) != sorted(set(days)):
        raise ValueError('invalid signal dates')
    if not full and len(days) != 1: raise ValueError('opening batch takes one day')
    changes = {}; snapshots = {}
    if full:
        for name, spec in EVENT['files'].items():
            if name.startswith(('notice-', 'review-', 'pcf-')): checked(OLD / name, spec[0])
        reviews(EVENT, OLD, days)
        for v in EVENT['reviews']:
            changes[v['new']] = pdf_changes(first_page(OLD / ('review-' + v['year'] + '.pdf')))
        changes['2026-10-19'] = october_change()
        day_set = set(days)
        for y in (2025, 2026):
            for row in read(inv, f'pool-{y}.json')['rows']:
                if row['day'] in day_set:
                    names = json.loads(row['names'])
                    if len(names) == len(set(names)) == 300:
                        snapshots[row['day']] = {canonical_name(s)[2:] for s in names}
    names = anchor(inv); by_day = {}
    for d in days:
        if d in changes: names = apply_change(names, *changes[d])
        verify_basket(inv, d, names)
        if d in snapshots and snapshots[d] != names: raise ValueError('full-weight snapshot differs: ' + d)
        if len(names) != 300: raise ValueError('incomplete reconstructed roster')
        by_day[d] = frozenset(names)
    return by_day, dict(etf_days=len(days), complete_weight_checks=len(snapshots),
                        changes={d: len(out) for d, (out, _) in changes.items()})


def main_names(names):
    def qualified(s): return s + ('.SH' if s.startswith('6') else '.SZ')
    return {canonical_name(qualified(s)) for s in names if main_board(qualified(s))}
