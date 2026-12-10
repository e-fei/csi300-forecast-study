"""Read official announcements, date-specific ETF baskets, and CSI total-return coverage."""
import datetime as dt
import json
import re
from decimal import Decimal
from html import unescape


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jload(path):
    return json.loads(path.read_bytes())


def first_page(path):
    from pypdf import PdfReader
    return PdfReader(path).pages[0].extract_text()


def pdf_changes(text):
    norm = re.sub(r'沪深\s*300\s*指数样本调整名单[：:]', 'SECTION300', text)
    require('SECTION300' in norm, 'missing CSI 300 heading')
    block = re.split(r'中证\s*500\s*指数', norm.split('SECTION300', 1)[1], maxsplit=1)[0]
    require('调出名单' in block and '调入名单' in block, 'missing direction headings')
    pairs = [codes for line in block.splitlines() if (codes := re.findall(r'(?<!\d)\d{6}(?!\d)', line))]
    require(pairs and all(len(p) == 2 for p in pairs), 'unpaired cells in official table')
    outgoing, incoming = (set(v) for v in zip(*pairs))
    require(len(outgoing) == len(incoming) == len(pairs) and not outgoing & incoming, 'duplicate review code')
    return outgoing, incoming


def basket(doc, day):
    data = doc['data']
    require(doc['status'] == 1 and data['secondDate'] == day, 'stale ETF trade date')
    meta = {r['label']: r['value'] for r in data['baseInfoContent']}
    require(meta['最新公告日期'] == day and meta['基金代码'] == '510330' and '沪深300' in meta['基金名称'], 'wrong basket')
    codes = [r['stockCode'] for r in data['stockResponseList']]
    require(len(set(codes)) == len(codes) == 300 and all(re.fullmatch(r'\d{6}', c) for c in codes), 'incomplete basket')
    return set(codes)


def reviews(conf, raw, days):
    samples, totals = [], []
    for v in conf['reviews']:
        year, old, new = v['year'], v['old'], v['new']
        require(days.index(new) == days.index(old) + 1, 'non-adjacent rebalance sessions')
        notice = jload(raw / f'notice-{year}.json')['data']
        text = re.sub(r'\s+', '', unescape(re.sub('<[^>]+>', '', notice['content'])))
        date = dt.date.fromisoformat(old)
        require(notice['publishDate'] == v['publish'] < old and
                f'{date.year}年{date.month}月{date.day}日收市后生效' in text, 'notice date/effect mismatch')
        name = f'review-{year}.pdf'
        require(any(a['fileUrl'] == conf['files'][name][1] for a in notice['enclosureList']), 'wrong attachment')
        outgoing, incoming = pdf_changes(first_page(raw / name))
        n = re.search(r'沪深300指数更换(\d+)只样本', text)
        require(n and int(n.group(1)) == len(outgoing) and v['out'] in outgoing and v['in'] in incoming, 'official changes mismatch')
        left, right = [basket(jload(raw / ('pcf-' + d.replace('-', '') + '.json')), d) for d in (old, new)]
        for d, pcf, old_side in ((old, left, True), (new, right, False)):
            for typ in ('out', 'in'):
                expected = old_side == (typ == 'out')
                samples.append(dict(announce=v['publish'], date=d, symbol=v[typ], direction=typ,
                                    expected_member=int(expected), etf_listed=int(v[typ] in pcf), agree=int((v[typ] in pcf) == expected)))
        removed, added = left - right, right - left
        totals.append(dict(year=year, old_date=old, new_date=new, official_out=len(outgoing), official_in=len(incoming),
                           basket_out=len(removed), basket_in=len(added), out_agree=len(removed & outgoing),
                           in_agree=len(added & incoming), unexpected_out=len(removed - outgoing), unexpected_in=len(added - incoming)))
        require(removed == outgoing and added == incoming, 'ETF basket differs from official change list; inspect source')
    return samples, totals


def benchmark(doc, expected_days):
    require(doc['success'] and str(doc['code']) == '200', 'bad CSI response')
    dates = []
    for row in doc['data']:
        require(row['indexCode'] == 'H00300' and row['indexNameCnAll'] == '沪深300全收益指数', 'wrong benchmark identity')
        value = Decimal(str(row['close']))
        require(value.is_finite() and value > 0, 'invalid benchmark close')
        dates.append(dt.datetime.strptime(row['tradeDate'], '%Y%m%d').date().isoformat())
    require(dates == sorted(set(dates)) and dates == expected_days, 'missing, extra, duplicated or out-of-order benchmark dates')
    return dict(code='H00300', first=dates[0], last=dates[-1], expected=len(expected_days), matched=len(dates),
                missing=0, extra=0, duplicates=0, coverage_only=True)


def event_documents(raw, conf):
    from pypdf import PdfReader
    div, halt = conf['dividend'], conf['halt']
    bank = ''.join(first_page(raw/'cmb-dividend.pdf').split())
    slash = lambda d: '/'.join(str(int(s)) for s in d.split('-'))
    require('600036' in bank and div['yuan_per_share']+'元（含税）' in bank and
            'A股'+slash(div['record'])+'－'+slash(div['ex'])+slash(div['pay']) in bank, 'dividend documentary fields mismatch')
    start = ''.join(first_page(raw/'gtja-halt.pdf').split())
    end = ''.join(first_page(raw/'gtja-resume.pdf').split())
    require('601211' in start and slash(halt['start']) in start and '停牌' in start and
            '601211' in end and slash(halt['resume']) in end and '复牌' in end, 'halt documents mismatch')
    sheet = PdfReader(raw/'factsheet.pdf').pages[1].extract_text()
    require('H00300' in sheet and '全收益指数' in sheet, 'missing total-return factsheet cross-check')
