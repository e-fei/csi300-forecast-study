"""Bundle the full simulated trade replay for local inspection, without a server."""
import argparse
import base64
from html import escape
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
HOME = 'https://e-fei.github.io/csi300-forecast-study/'


def check_destination(path, site):
    """Keep the identified ledger out of public builds and historical runs."""
    if path.suffix != '.html' or path.is_relative_to(site):
        raise ValueError('Choose an HTML file outside the site directory')
    roots = (ROOT/'private_runs', Path('/private/tmp'))
    root = next((r for r in roots if path.is_relative_to(r)), None)
    if root is None or path.parent == root:
        raise ValueError('Choose a private subdirectory of private_runs or /private/tmp')
    parent = path.parent
    while parent != root:
        if (parent/'.git').exists() or (parent/'manifest.json').exists():
            raise ValueError('Cannot write into a repository or recorded run')
        parent = parent.parent
    if root == ROOT/'private_runs' and (ROOT/'evidence'/path.relative_to(root).parts[0]).exists():
        raise ValueError('Use a new directory to preserve the original experiment')


def data_uri(path, mime):
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def bundle(site, data):
    assigned = re.fullmatch(r'\s*window\.CSI_REPLAY\s*=\s*(\{.*\})\s*;\s*',
                            data.read_text(encoding='utf-8'), re.DOTALL)
    if not assigned:
        raise ValueError('Expected the JS file exported by build_trade_replay.py')
    payload = json.loads(assigned[1])
    if payload.get('private') is not True or len(payload['days']) != 252:
        raise ValueError('Expected the private 252-session export')
    # Encode data as JSON, never inline an arbitrary script from the data file.
    encoded = json.dumps(payload, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    doc = (site/'replay.html').read_text(encoding='utf-8')
    doc = re.sub(r'(<html\b[^>]*\blang=)"[^"]+"', r'\1"zh-CN"', doc, count=1)
    doc = re.sub(r'<title>.*?</title>', '<title>沪深 300 · LightGBM 逐日交易回放（本地版）</title>',
                 doc, count=1, flags=re.DOTALL)
    doc = re.sub(r'href="(?:\./)?index\.html(#[^"]*)?"',
                 lambda m: f'href="{HOME}{m[1] or ""}"', doc)
    assets = site/'assets'
    font = data_uri(assets/'inter-latin.woff2', 'font/woff2')
    icon = data_uri(assets/'mark.svg', 'image/svg+xml')
    license_text = escape((assets/'Inter-OFL.txt').read_text(encoding='utf-8'), quote=False)
    embedded = set()

    def inline_link(match):
        href = match[1].split('?')[0].removeprefix('./')
        if href == 'assets/inter-latin.woff2':
            return ''  # Its data URL is in the font face declaration.
        if href == 'assets/mark.svg':
            embedded.add(href)
            return f'<link rel="icon" type="image/svg+xml" href="{icon}">'
        if href in ('style.css', 'replay.css'):
            css = (site/href).read_text(encoding='utf-8')
            css = css.replace('assets/inter-latin.woff2', font)
            if '</style' in css.lower() or '@import' in css or re.search(r'url\((?!data:|#)', css):
                raise ValueError(f'Unresolved asset in {href}')
            embedded.add(href)
            return f'<style>\n{css}\n</style>'
        raise ValueError(f'Unexpected external link {href}')

    doc = re.sub(r'<link\b[^>]*\bhref="([^"]+)"[^>]*>', inline_link, doc)
    if embedded != {'style.css', 'replay.css', 'assets/mark.svg'} or font not in doc:
        raise ValueError('Missing replay styles, icon or font')
    for asset in ('replay-data.js', 'replay.js'):
        pattern = rf'<script\b[^>]*\bsrc="(?:\./)?{re.escape(asset)}(?:\?[^"]*)?"[^>]*>\s*</script>'
        doc, count = re.subn(pattern, '', doc)
        if count != 1:
            raise ValueError(f'Expected one reference to {asset}')
    script = (site/'replay.js').read_text(encoding='utf-8')
    if '</script' in script.lower() or '</body>' not in doc or re.search(r'<\w+\b[^>]*\ssrc=', doc):
        raise ValueError('Unexpected markup or unresolved resource')
    end = (f'<template id="inter-ofl">{license_text}</template>\n'
           f'<script>window.CSI_REPLAY={encoded};</script>\n'
           f'<script>\n{script}\n</script>\n</body>')
    return doc.replace('</body>', end, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    site, output = args.site.resolve(), args.output.resolve()
    check_destination(output, site)
    rendered = bundle(site, args.data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent, delete=False) as tmp:
        tmp.write(rendered)
    Path(tmp.name).replace(output)


if __name__ == '__main__':
    main()
