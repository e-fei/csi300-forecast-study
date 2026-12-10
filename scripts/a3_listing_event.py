"""Provenance for the one stock-credit event newly held by an A3 control account."""
from html.parser import HTMLParser
import re
import subprocess

from account_common import RAW
from build_lightgbm_labels import checked


class EventRows(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows = []; self.row = None; self.cell = None; self.title = ''; self.in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == 'title': self.in_title = True
        if tag == 'tr': self.row = []
        if tag == 'td' and self.row is not None: self.cell = []

    def handle_data(self, data):
        if self.in_title: self.title += data
        if self.cell is not None: self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == 'title': self.in_title = False
        if tag == 'td' and self.cell is not None:
            self.row.append(''.join(''.join(self.cell).split())); self.cell = None
        if tag == 'tr' and self.row is not None:
            self.rows.append(self.row); self.row = None; self.cell = None


def listing_row(html, row):
    parsed = EventRows(); parsed.feed(html); parsed.close()
    if row['symbol'][2:] not in parsed.title or not row['announcement'] < row['record'] < row['ex'] <= row['listing']:
        raise ValueError('stock or dates on transfer corroboration')
    # Require an explicit trading date, not the separate ex-date/credit rows in the same notice.
    hits = [r for r in parsed.rows if len(r)>=3 and r[0] == row['announcement'] and r[2].startswith('转增上市日')
            and re.fullmatch('2021年年度转增，10转增10转增上市日，'+re.escape(row['listing']),r[1])]
    if len(hits)!=1: raise ValueError('missing or duplicate explicit transfer-listing row')


def corroborated_listing(market, listing, r, fetch=False):
    for name, url, digest in [('issuer_file','issuer_url','issuer_sha256'),('event_file','event_url','event_sha256')]:
        path = RAW/'market-notices'/r[name]
        if fetch and not path.exists():
            part = path.with_suffix('.part')
            subprocess.run(['curl','-fsSL','--compressed','--retry','1','--max-time','35','-o',str(part),r[url]], check=True)
            checked(part,r[digest]).replace(path)
        checked(path, r[digest])
    listing_row((RAW/'market-notices'/r['event_file']).read_bytes().decode('gb18030',errors='replace'), r)
    evs = [ev for ev in market.events[r['record']] if ev['symbol']==r['symbol'] and r['notice'] in ev['notice'].split(',')]
    if len(evs)!=1: raise ValueError('notice did not match one entitlement')
    ev = evs[0]; key = (r['symbol'],r['ex'])
    if ((ev['ex'],ev['pay'],100*ev['cash'],ev['cap'],ev['bonus'])!=(r['ex'],r['listing'],50,1,0)
            or ev['problem'] or (key in listing and listing[key]!=r['listing']) or r['listing'] not in market.calendar):
        raise ValueError('announcement and sealed entitlement disagree')
    return {**listing, key: r['listing']}
