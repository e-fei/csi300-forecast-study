"""Read issuer notices locally, keep exact matching excerpts rather than invent listing dates."""
import argparse
import json
import re
from datetime import date
from pypdf import PdfReader

from account_common import RAW, ROOT, recorded, sha, write_json


def listing_date(reader,exchange):
    text='\n'.join(page.extract_text(extraction_mode='layout') or '' for page in reader.pages)
    compact=re.sub(r'\s+','',text)
    if exchange=='SZ':
        match=re.search(r'(?:起始交易日|上市交易日|上市流通日|上市日期)(?:期)?(?:为|是|：|:)?(20\d{2})年(\d{1,2})月(\d{1,2})日',compact)
        if match: return date(*map(int,match.groups())).isoformat(),compact[max(0,match.start()-25):match.end()+5]
    else:
        # Read separate date cells from the A-share row, only when the column headings agree.
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if not re.match(r'^\s*[AＡ]\s*股',line): continue
            header=''.join(''.join(lines[max(0,i-7):i]).split()); dates=re.findall(r'(20\d{2})[/\-.年](\d{1,2})[/\-.月](\d{1,2})(?:日)?',line)
            if '上市日' not in header or '除权' not in header or len(dates) not in (3,4): continue
            # SH table: record date, ex date, new tradable shares, then optional payment.
            if '现金红利发放日' in header and len(dates)!=4: continue
            return date(*map(int,dates[2])).isoformat(),header[-120:]+' '+line.strip()
    return None,''


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--events',required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    with recorded(a.run_id,['scripts/resolve_account_notices.py'],'Extract listing dates from issuer PDFs; no portfolio input') as (out,local,m,log):
        src=ROOT/'evidence'/a.events; lock=json.loads((src/'issuer-notices.json').read_bytes()); m['issuer_source']=sha(src/'manifest.json');m['event_run']=a.events
        payment={r['INFO_CODE']:r for f in RAW.glob('payments-*.json') for r in json.loads(f.read_bytes())['result']['data']}
        found=[]; unresolved=[]
        for ref,entry in sorted(lock.items()):
            f=RAW/'market-notices'/(ref+'.pdf'); r=payment[ref]; code,exch=r['SECUCODE'].split('.'); ex=r['EX_DIVIDEND_DATE'][:10]
            if sha(f)!=entry['sha256']: raise ValueError('issuer document changed')
            listing,excerpt=listing_date(PdfReader(f),exch); sym=exch.lower()+code
            if listing and ex<=listing: found.append(dict(symbol=sym,ex=ex,listing=listing,notice=ref,excerpt=excerpt))
            else: unresolved.append(ref)
        write_json(local/'listing.json',found);write_json(local/'unparsed.json',unresolved);m['resolved']=len(found);m['unparsed']=len(unresolved);log(f'{len(found)}/{len(lock)} listing dates parsed; unresolved notices cannot unlock held shares')
