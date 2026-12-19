"""Build the editable two-column paper from the frozen experiment tables."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence'
PR = ROOT / 'private_runs'
FINAL = 'master-cutoff-20261129-a'
FULL_W_CM = 17.0
COL_W_CM = 8.125
COLUMN_GAP = Cm(0.75).twips
BLACK = RGBColor.from_string('111827')
NAVY = RGBColor.from_string('112B4F')
SUB_NAVY = RGBColor.from_string('1B365D')
RICH_TOKEN = re.compile(r'(\*\*\{[^}]+\}|\^\{[^}]+\}|_\{[^}]+\}|\*\{[^}]+\})')


def add_rich_runs(paragraph, text: str, bold: bool = False, size_pt: float = None):
    """Render lightweight inline math/emphasis markup (**{bold}, ^{sup}, _{sub}, *{italic})."""
    for part in RICH_TOKEN.split(text):
        if not part:
            continue
        if part.startswith('**{') and part.endswith('}'):
            r = paragraph.add_run(part[3:-1])
            r.bold = True
        elif part.startswith('^{') and part.endswith('}'):
            r = paragraph.add_run(part[2:-1])
            r.font.superscript = True
        elif part.startswith('_{') and part.endswith('}'):
            r = paragraph.add_run(part[2:-1])
            r.font.subscript = True
        elif part.startswith('*{') and part.endswith('}'):
            r = paragraph.add_run(part[2:-1])
            r.italic = True
        else:
            r = paragraph.add_run(part)
        if bold:
            r.bold = True
        if size_pt is not None:
            r.font.size = Pt(size_pt)


def fmt(x: float, n: int = 2, signed: bool = False) -> str:
    s = f'{x:+,.{n}f}' if signed else f'{x:,.{n}f}'
    return s.replace('-', '−')


def load_paper_tables():
    """Assemble ten tables, including factor rationale, hyperparameters, and diagnostics."""
    # Table 1: 20 Point-in-time factors with definitions and economic rationale
    t1_headers = ['Factor group', 'No.', 'Feature definitions (signal-close lookback)', 'Economic rationale & signal captured']
    t1_rows = [
        ['Trend & momentum', '6', '1-, 5-, 10-, and 20-day returns; close vs. 5- and 20-day means', 'Short-to-medium price persistence, breakout, and reversion'],
        ['Risk & range', '6', '5- and 20-day vol.; daily & 5-day (H − L)/C; close loc.; 20-day downside', 'Volatility clustering, intraday pressure, and left-tail risk'],
        ['Trading activity', '4', 'Log ratios of 1- and 5-day mean volume & traded value to 20-day means', 'Abnormal liquidity surges, attention, and volume confirmation'],
        ['Market conditions', '4', 'CSI 300 index returns (1, 5, 20 days) and 20-day index volatility', 'Bull/bear trend and volatility regimes for conditioning'],
    ]

    # Table 2: Verified model architectures, hyperparameters, and cutoff training settings
    t2_hp_headers = ['Model', 'Architecture & capacity', 'Optimization, regularization & seeds', 'Cutoff training protocol']
    t2_hp_rows = [
        ['LightGBM [1]', '80 leaf-wise trees, ≤15 leaves, ≥300 samples/leaf, 127 bins', 'LR 0.035, L2 λ = 10, squared loss, deterministic, seed 73', '492,872 price / 490,746 rank; frozen'],
        ['MASTER [2]', 'Width 256, 8-day lag, market gate, 4 temporal + 2 peer heads', 'Adam LR 10^{−5}, dropout 0.5, clip 1.0, ≤8 ep. (pat. 2), seeds 0–4', '120 fits (3 folds, 2 A800s); 10 CPU refits (42 ep.)'],
        ['Ridge / 50:50', 'L2 linear price baseline; 50:50 yuan price & rank-pct. blend', 'Ridge α = 0.01N (Cholesky); train-only z-score', 'All labels realized by 10 Oct 2025'],
    ]

    # Table 2: Five-session closing-price error + 95% block bootstrap CI
    price = pd.read_csv(PR / FINAL / 'five-day-price.csv').set_index(['model', 'subset'])
    unc = pd.read_csv(EV / 'paper-20261210-a' / 'price-uncertainty.csv').set_index('model')
    p_labels = [
        ('unchanged', 'Unchanged price'),
        ('ridge', 'Ridge regression'),
        ('lightgbm', 'LightGBM'),
        ('master', 'MASTER'),
        ('fusion', '50:50 blend'),
    ]
    t2_headers = ['Predictor', 'MAE', 'Median', '90th pct.', 'Ex-date MAE', 'MAE gain [95% CI] × 1,000']
    best_mae = min(price.loc[(k, 'all'), 'mae_yuan'] for k, _ in p_labels)
    best_med = min(price.loc[(k, 'all'), 'median_abs_error_yuan'] for k, _ in p_labels)
    best_p90 = min(price.loc[(k, 'all'), 'p90_abs_error_yuan'] for k, _ in p_labels)
    best_ex = min(price.loc[(k, 'ex_action'), 'mae_yuan'] for k, _ in p_labels)
    best_gain = max(unc.loc[k, 'improvement'] for k, _ in p_labels if k != 'unchanged')

    def mark_best(text: str, is_best: bool) -> str:
        return f'**{{{text}}}' if is_best else text

    t2_rows = []
    for k, lbl in p_labels:
        mae_v = price.loc[(k, 'all'), 'mae_yuan']
        med_v = price.loc[(k, 'all'), 'median_abs_error_yuan']
        p90_v = price.loc[(k, 'all'), 'p90_abs_error_yuan']
        ex_v = price.loc[(k, 'ex_action'), 'mae_yuan']
        if k == 'unchanged':
            ci_str = 'Reference'
        else:
            r = unc.loc[k]
            ci_raw = f"{fmt(r.improvement * 1000, 2, True)} [{fmt(r.low * 1000, 1, True)}, {fmt(r.high * 1000, 1, True)}]"
            ci_str = mark_best(ci_raw, r.improvement == best_gain)
        t2_rows.append([
            lbl,
            mark_best(fmt(mae_v, 4), mae_v == best_mae),
            mark_best(fmt(med_v, 4), med_v == best_med),
            mark_best(fmt(p90_v, 4), p90_v == best_p90),
            mark_best(fmt(ex_v, 4), ex_v == best_ex),
            ci_str,
        ])

    # Table 3: Prespecified V1 Formal Accounts (2025-10-10 to 2026-10-23)
    acc = pd.read_csv(PR / FINAL / 'five-accounts.csv').set_index('model')
    ranks = pd.read_csv(PR / FINAL / 'rank-scores.csv').set_index('model')
    m_order = [
        ('repaired', 'LightGBM rank'),
        ('fusion', '50:50 rank blend'),
        ('master', 'MASTER rank'),
        ('price_head', 'LightGBM price return'),
        ('momentum20', '20-day momentum'),
    ]
    t3_rows = []
    for k, lbl in m_order:
        a = acc.loc[k]
        t3_rows.append([
            lbl,
            fmt(a.final_yuan, 2),
            fmt(a.return_pct, 2, True),
            fmt(a.excess_pp, 2, True),
            fmt(a.max_dd_pct, 2),
            fmt(a.sharpe_daily_rf0, 3, True),
            fmt(a.exposure_pct, 1),
            fmt(a.frictions_yuan, 2),
            fmt(ranks.loc[k, 'mean_daily_rank_ic'], 4),
        ])
    b0 = acc.iloc[0]
    t3_rows.append([
        'CSI 300 total return',
        fmt(100000.0 * (1.0 + b0.benchmark_pct / 100.0), 2),
        fmt(b0.benchmark_pct, 2, True),
        '0.00',
        fmt(b0.benchmark_max_dd_pct, 2),
        '—',
        '100.0',
        '0.00',
        '—',
    ])

    # Table 4: MASTER 2x2 Historical Ablation (120 A800 fits)
    history = pd.read_csv(EV / 'master-matrix-20261129-a' / 'history-scores.csv')
    h = history[history.seed.eq('ensemble')].set_index(['variant', 'year'])
    t4_headers = ['Architecture variant', 'Gate', 'Peers', '2022', '2023', '2024']
    t4_rows = [
        [lbl, g, pe, *[fmt(h.loc[(k, y), 'mean_daily_rank_ic'], 4) for y in (2022, 2023, 2024)]]
        for k, lbl, g, pe in [
            ('full', 'Full MASTER', 'On', 'On'),
            ('no_market', 'No market gate', 'Off', 'On'),
            ('no_peers', 'No peer attention', 'On', 'Off'),
            ('neither', 'Both removed', 'Off', 'Off'),
        ]
    ]

    # Table 5: Execution Cost & Rebalancing Horizon Sensitivity (27 historical accounts)
    sens = pd.read_csv(EV / 'history-sensitivity-20261209-a' / 'comparison.csv').set_index(['model', 'year', 'scenario'])
    t5_headers = ['Ranker', '2022 (%)', '2023 (%)', '2024 (%)']
    t5_rows = [
        [
            lbl,
            *[
                ' / '.join(fmt(sens.loc[(k, y, sc), 'return_pct'], 1, True) for sc in ('base', 'double_cost', 'ten_sessions'))
                for y in (2022, 2023, 2024)
            ],
        ]
        for k, lbl in [
            ('repaired_labels', 'LightGBM rank'),
            ('master', 'MASTER rank'),
            ('mom75_lowvol25', 'Momentum + low volatility'),
        ]
    ]

    # Table 6: Post-Period Exploratory Hybrid Strategies (Results and three-year replay)
    exp_cmp = pd.read_csv(EV / 'master-explore-20261206-e' / 'comparison.csv').set_index('model')
    hist_fix = pd.read_csv(EV / 'blend-history-fix-20261209-a' / 'comparison.csv').set_index(['year', 'model'])
    exp_order = [
        ('lgb_mom75', 'Momentum + LightGBM', True),
        ('master12_mom75', 'Momentum + extended MASTER', False),
        ('mom75_lowvol25', 'Momentum + low volatility', True),
        ('mom75_lowvol25_bearhalf', 'Momentum + low volatility†', True),
        ('master12_mom75_bearhalf', 'Momentum + extended MASTER†', False),
        ('lgb_mom75_bearhalf', 'Momentum + LightGBM†', True),
        ('momentum20', '20-day momentum', True),
        ('tri_mom50_lgb25_master25', 'Momentum + both models', False),
        ('mom75_lowdown25', 'Momentum + low downside risk', False),
    ]
    t6_rows = []
    for k, lbl, has_hist in exp_order:
        r = exp_cmp.loc[k]
        return_to_drawdown = r.return_pct / r.max_dd_pct
        if has_hist:
            h_str = ' / '.join(fmt(hist_fix.loc[(y, k), 'return_pct'], 1, True) for y in (2022, 2023, 2024))
        else:
            h_str = '—'
        t6_rows.append([
            lbl,
            fmt(r.final_yuan, 2),
            fmt(r.return_pct, 2, True),
            fmt(r.excess_pp, 2, True),
            fmt(r.max_dd_pct, 2),
            fmt(return_to_drawdown, 2, True),
            h_str,
        ])

    checks = pd.read_csv(EV / 'paper-20261210-a' / 'selection-diagnostics.csv').set_index('model')
    shortlist = []
    for k, label in m_order:
        c = checks.loc[k]
        assert c.dates == 50 and c.top_observed == 500
        shortlist.append([label, fmt(c.top_pct, 3, True), fmt(c.universe_pct, 3, True),
                          fmt(c.gap_pp, 3, True), str(int(c.wins)), fmt(ranks.loc[k, 'mean_daily_rank_ic'], 4)])
    exposure = []
    for k, label in m_order:
        c = checks.loc[k]
        x = acc.loc[k]
        exposure.append([label, fmt(x.exposure_pct,1), fmt(x.return_pct,2,True), fmt(c.lagged_index_pct,2,True),
                         fmt(c.exposure_gap_pp,2,True),fmt(c.net_minus_lagged_pp,2,True)])
    source = PR/'formal-ledger-20261129-a'
    decisions = pd.read_csv(source/'decisions.csv.gz').query("model=='repaired' and signal_date=='2026-01-13' and state=='order'")
    orders = pd.read_csv(source/'orders.csv.gz').query("model=='repaired' and date=='2026-01-14'").set_index('symbol')
    trade = []
    for r in decisions.sort_values(['selection','rank'], ascending=[False,True]).itertuples():
        sent = r.symbol in orders.index
        fill = orders.loc[r.symbol] if sent else None
        fees = sum(fill[k+'_cent'] for k in ('commission','transfer','stamp','slippage','dividend_tax')) if sent else 0
        assert sent or r.reservation=='no_prior_slot'
        trade.append([r.symbol[2:], str(int(r.rank)), 'Sell' if r.held else 'Buy', fmt(abs(r.target-r.held),0),
                      fmt(fill.filled,0) if sent else '0', fmt(fees/100), 'Filled' if sent else 'No free slot'])
    assert len(trade)==6 and len(orders)==4
    return {
        1: (t1_headers, t1_rows),
        2: (t2_hp_headers, t2_hp_rows),
        3: (t2_headers, t2_rows),
        4: (['Selection rule', 'Top ten (%)', 'Universe (%)', 'Spread (pp)', 'Wins / 50', 'RankIC'], shortlist),
        5: (['Strategy', 'End (CNY)', 'Net (%)', 'Excess (pp)', 'MDD (%)', 'Sharpe', 'Equity (%)', 'Cost (CNY)'], [row[:-1] for row in t3_rows]),
        6: (['Strategy','Equity (%)','Net (%)','Weighted index (%)','Exposure effect','Residual'], exposure),
        7: (['Stock','Rank','Side','Target','Filled','Costs (CNY)','Status'], trade),
        8: (t4_headers, t4_rows),
        9: (t5_headers, t5_rows),
        10: (['Momentum with', 'End (CNY)', 'Net (%)', 'Excess (pp)', 'MDD (%)', 'Net / MDD', '2022 / 2023 / 2024 (%)'], [[r[0].replace('Momentum + ', '').replace('20-day momentum','No other signal'), *r[1:]] for r in t6_rows]),
    }


def xml_el(tag: str, **attrs):
    n = OxmlElement(tag)
    for k, v in attrs.items():
        n.set(qn(k), str(v))
    return n


def set_section_columns(section, num_cols: int, space_twips: int = 340):
    sectPr = section._sectPr
    for existing in list(sectPr.findall(qn('w:cols'))):
        sectPr.remove(existing)
    cols = xml_el('w:cols', **{'w:num': str(num_cols), 'w:space': str(space_twips)})
    sectPr.append(cols)


def set_typeface(style, size_pt: float, bold: bool = False):
    style.font.name = 'Times New Roman'
    style.font.size = Pt(size_pt)
    style.font.color.rgb = BLACK
    style.font.bold = bold
    rFonts = style._element.get_or_add_rPr().rFonts
    for k, v in [('ascii', 'Times New Roman'), ('hAnsi', 'Times New Roman'), ('eastAsia', 'Songti SC')]:
        rFonts.set(qn('w:' + k), v)
    for k in ['asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme']:
        rFonts.attrib.pop(qn('w:' + k), None)


def add_hyperlink_run(paragraph, label: str, url: str):
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = paragraph.add_run(label)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12.5)
    run.font.color.rgb = RGBColor.from_string('114D90')
    run.font.underline = True
    link.append(run._r)
    paragraph._p.append(link)


def title_mark(paragraph, key, width):
    """Exclude decorative images from the numbered research figures."""
    art = Path(__file__).with_name('paper_art') / (key + '.png')
    run = paragraph.add_run()
    mark = run.add_picture(str(art), width=Pt(width))
    for edge in 'TBLR':
        mark._inline.set('dist'+edge, '0')
    props = mark._inline.docPr
    props.set('name', 'Title artwork – ' + key)
    props.set('descr', '')
    ext = OxmlElement('a:extLst')
    item = OxmlElement('a:ext')
    item.set('uri', '{C183D7F6-B498-43B3-948B-1728B52AA6E4}')
    ns = 'http://schemas.microsoft.com/office/drawing/2017/decorative'
    etree.SubElement(item, '{'+ns+'}decorative', nsmap={'adec':ns}, val='1')
    ext.append(item)
    props.append(ext)
    return run


def page_art(paragraph, key, label, width, height, top, layer, x=None):
    """Pin a decoration to the page, behind the editable type, without reflow."""
    run = title_mark(paragraph, key, width)
    inline = run._r.xpath('./w:drawing/wp:inline')[0]
    anchor = OxmlElement('wp:anchor')
    for k, v in dict(distT=0, distB=0, distL=0, distR=0, simplePos=0,
                     relativeHeight=251650000 + layer, behindDoc=1, locked=1,
                     layoutInCell=1, allowOverlap=1).items():
        anchor.set(k, str(v))
    etree.SubElement(anchor, qn('wp:simplePos'), x='0', y='0')
    for axis, pt in [('H', x), ('V', top)]:
        pos = etree.SubElement(anchor, qn('wp:position'+axis), relativeFrom='page')
        if pt is None:
            etree.SubElement(pos, qn('wp:align')).text = 'center'
        else:
            etree.SubElement(pos, qn('wp:posOffset')).text = str(int(Pt(pt)))
    extent = inline.find(qn('wp:extent'))
    extent.set('cy', str(int(Pt(height))))
    anchor.append(extent)
    etree.SubElement(anchor, qn('wp:effectExtent'), l='0', t='0', r='0', b='0')
    etree.SubElement(anchor, qn('wp:wrapNone'))
    props = inline.find(qn('wp:docPr'))
    props.set('name', label)
    if key == 'folio-note':
        props.set('id', '1001')
    anchor.append(props)
    anchor.append(inline.find(qn('wp:cNvGraphicFramePr')))
    graphic = inline.find(qn('a:graphic'))
    graphic.find('.//' + qn('a:xfrm') + '/' + qn('a:ext')).set('cy', str(int(Pt(height))))
    anchor.append(graphic)
    inline.getparent().replace(inline, anchor)
    return graphic


def side_ornament(paragraph, right=False):
    """Place one half of the matched watercolor pair behind the first-page title."""
    height, inset, top = 212, (26 if right else 21), 21
    width = height / 2
    x = Cm(21).pt - inset - width if right else inset
    graphic = page_art(paragraph, 'bull-bear', 'Watercolor bear' if right else 'Watercolor bull',
                       width, height, top, 2 if right else 1, x)
    fill = graphic.find('.//' + qn('pic:blipFill'))
    # Match the paper white in Word without changing the original watercolor.
    etree.SubElement(fill.find(qn('a:blip')), qn('a:lum'), bright='1500', contrast='1000')
    clip = OxmlElement('a:srcRect')
    clip.set('l' if right else 'r', '50000')
    fill.insert(1, clip)


def page_number(footer):
    """One shared live PAGE field sits over the blank medallion in every section."""
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_typeface(footer.style, 12, True)
    footer.style.font.color.rgb = RGBColor.from_string('102E59')
    page_art(footer, 'folio-note', 'Banknote ornament', 64, 26, 799.1, 4)
    footer.add_run()._r.append(xml_el('w:fldChar', **{'w:fldCharType':'begin'}))
    instruction = OxmlElement('w:instrText')
    instruction.text = 'PAGE'
    footer.add_run()._r.append(instruction)
    footer.add_run()._r.append(xml_el('w:fldChar', **{'w:fldCharType':'separate'}))
    footer.add_run('1')
    footer.add_run()._r.append(xml_el('w:fldChar', **{'w:fldCharType':'end'}))


def add_docx_table(d, headers, rows, width_cm: float, weights: list, left=(0,), highlight_rows=()):
    t = d.add_table(rows=1, cols=len(headers))
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    total_w = sum(weights)
    col_widths = [Cm(w * width_cm / total_w) for w in weights]
    for col, cw in zip(t.columns, col_widths):
        col.width = cw
    margins = xml_el('w:tblCellMar')
    for side, num in [('top', 22), ('bottom', 22), ('left', 40), ('right', 40)]:
        margins.append(xml_el('w:' + side, **{'w:w': num, 'w:type': 'dxa'}))
    t._tbl.tblPr.append(margins)

    for k, row in enumerate([headers, *rows]):
        cells = t.rows[0].cells if k == 0 else t.add_row().cells
        trPr = t.rows[k]._tr.get_or_add_trPr()
        trPr.append(xml_el('w:cantSplit'))
        if k == 0:
            trPr.append(xml_el('w:tblHeader', **{'w:val': 1}))
        emphasized = (k > 0) and ((k - 1) in highlight_rows)
        for i, (cell, val) in enumerate(zip(cells, row)):
            cell.width = col_widths[i]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = 'Paper Cell'
            p.paragraph_format.keep_with_next = k < len(rows)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i in left else WD_ALIGN_PARAGRAPH.RIGHT
            if (len(headers) == 4 and len(rows) == 4 and i == 1) or (len(headers) == 7 and i in (1,2,6) and len(rows)==6):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_rich_runs(p, str(val), bold=(k == 0) or emphasized)
            tcPr = cell._tc.get_or_add_tcPr()
            if k == 0 or k == len(rows):
                border = xml_el('w:tcBorders')
                if k == 0:
                    border.append(xml_el('w:top', **{'w:val': 'single', 'w:sz': 10, 'w:color': '0F172A'}))
                border.append(xml_el('w:bottom', **{'w:val': 'single', 'w:sz': 6 if k == 0 else 10, 'w:color': '334155'}))
                tcPr.append(border)
    return t


TITLE = 'Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares'

REFERENCES = (
    '[1] G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 30, 2017.',
    '[2] T. Li et al. MASTER: Market-Guided Stock Transformer for Stock Price Forecasting. AAAI 38(1), 162–170, 2024. doi:10.1609/aaai.v38i1.27767.',
    '[3] X. Yang et al. Qlib: An AI-Oriented Quantitative Investment Platform. arXiv:2009.11189, 2020.',
    '[4] TongdaXin daily archive and Ricequant daily bundle, November 2026. CSI announcements and ChinaAMC ETF 510330 baskets.',
    '[5] S. Gu, B. Kelly, and D. Xiu. Empirical Asset Pricing via Machine Learning. Review of Financial Studies 33(5), 2223–2273, 2020.',
    '[6] M. Leippold, Q. Wang, and W. Zhou. Machine Learning in the Chinese Stock Market. Journal of Financial Economics 145(2), 64–82, 2022.',
    '[7] R. Novy-Marx and M. Velikov. A Taxonomy of Anomalies and Their Trading Costs. Review of Financial Studies 29(1), 104–147, 2016.',
    '[8] A. Moreira and T. Muir. Volatility-Managed Portfolios. Journal of Finance 72(4), 1611–1644, 2017.',
)


def configure_document(document):
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2)
    section.top_margin, section.bottom_margin = Cm(1.7), Cm(1.65)
    section.footer_distance = Cm(0.8)
    set_section_columns(section, 1, COLUMN_GAP)

    style = document.styles['Normal']
    set_typeface(style, 9.85)
    style.paragraph_format.line_spacing = Pt(12.35)
    style.paragraph_format.space_after = Pt(3.8)
    style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    style.paragraph_format.widow_control = True
    rPr = style._element.get_or_add_rPr()
    for old_lang in list(rPr.findall(qn('w:lang'))):
        rPr.remove(old_lang)
    rPr.append(xml_el('w:lang', **{'w:val': 'en-US', 'w:eastAsia': 'zh-CN'}))

    settings = document.settings.element
    if settings.find(qn('w:autoHyphenation')) is None:
        settings.append(xml_el('w:autoHyphenation', **{'w:val': '1'}))
    if settings.find(qn('w:hyphenationZone')) is None:
        settings.append(xml_el('w:hyphenationZone', **{'w:val': '360'}))

    for name, size, before, after in [
        ('Title', 21, 0, 9),
        ('Heading 1', 12.6, 3, 5.5),
        ('Heading 2', 11.1, 4.5, 3.5),
    ]:
        style = document.styles[name]
        set_typeface(style, size, True)
        style.font.color.rgb = BLACK
        paragraph = style.paragraph_format
        paragraph.space_before, paragraph.space_after = Pt(before), Pt(after)
        paragraph.line_spacing = 1.06
        paragraph.keep_with_next = True
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == 'Title' else WD_ALIGN_PARAGRAPH.LEFT
        ppr = style._element.get_or_add_pPr()
        for rule in ppr.findall(qn('w:pBdr')):
            ppr.remove(rule)

    for name, size, line, before, after in [
        ('Paper Caption', 8.9, 10.8, 3.0, 6.5),
        ('Table Caption', 9.0, 10.8, 6.0, 4.0),
        ('Paper Note', 8.5, 10.4, 4.0, 6.0),
        ('Paper Cell', 8.85, 10.5, 0, 0),
        ('Paper Graphic', 9, 10, 3.0, 0),
        ('Paper Equation', 9.6, 12.2, 2.0, 3.8),
        ('Paper Author', 10.5, 13.5, 0, 3),
        ('Reference', 8.35, 9.45, 0, 1.2),
        ('Section Break', 1, 1, 0, 0),
    ]:
        style = document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = document.styles['Normal']
        set_typeface(style, size)
        paragraph = style.paragraph_format
        paragraph.line_spacing = Pt(line)
        paragraph.space_before, paragraph.space_after = Pt(before), Pt(after)
        paragraph.keep_with_next = name in ('Paper Graphic', 'Table Caption')
        if name == 'Paper Graphic':
            paragraph.line_spacing = 1.0
        if name in ('Paper Author', 'Paper Graphic', 'Paper Caption'):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif name in ('Table Caption', 'Paper Note', 'Reference', 'Paper Equation', 'Section Break'):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if name == 'Reference':
            paragraph.left_indent, paragraph.first_line_indent = Cm(0.43), Cm(-0.43)
        if name == 'Paper Equation':
            from docx.enum.text import WD_TAB_ALIGNMENT
            paragraph.tab_stops.add_tab_stop(Cm(3.75), WD_TAB_ALIGNMENT.CENTER)
            paragraph.tab_stops.add_tab_stop(Cm(COL_W_CM), WD_TAB_ALIGNMENT.RIGHT)

    page_number(section.footer.paragraphs[0])


FIGURES = {
    1: ('fig2_master_original.png', FULL_W_CM * 0.86),
    2: ('fig1_lgb_original.png', COL_W_CM * 0.55),
    3: ('fig3_price_forecast.png', FULL_W_CM * 0.98),
    4: ('fig4_frozen_accounts.png', FULL_W_CM * 0.98),
    5: ('fig5_drawdown_replay.png', COL_W_CM * 0.98),
    6: ('fig6_historical_ablations.png', FULL_W_CM * 0.98),
    7: ('fig7_exploratory_hybrids.png', FULL_W_CM * 0.98),
}
WIDTHS = {
    1: [2.75, 0.85, 7.15, 6.25],
    2: [2.10, 4.95, 5.40, 4.55],
    3: [3.45, 1.65, 1.9, 2, 2.5, 5.5],
    4: [4.7, 2.5, 2.75, 2.6, 2.1, 2.35],
    5: [3.75, 2.35, 1.55, 1.95, 1.85, 1.55, 1.95, 2.05],
    6: [4.15, 2.3, 1.9, 3.55, 3.0, 2.1],
    7: [2.35,1.45,1.9,2.4,2.1,3.05,3.75],
    8: [5.6, 1.75, 1.75, 2.6, 2.6, 2.7],
    9: [4.85, 4.05, 4.05, 4.05],
    10: [3.3, 2.1, 1.5, 1.9, 1.8, 1.9, 4.5],
}
HIGHLIGHTS = {4:(0,), 5:(0,), 6:(0,), 8:(0,), 10:(0,1,2)}


def build_editable_docx(assets, output, author, author_class, student_id, repo_url, site_url,
                        tables, language='en'):
    zh = language == 'zh'
    document = Document()
    configure_document(document)
    document.core_properties.author = author
    document.core_properties.subject = 'Machine Learning Investment Coursework, Task 2'
    if zh:
        from task2_zh_tables import localize
        localize(tables, document)

    def columns(count, new_page=False):
        section = document.add_section(WD_SECTION.NEW_PAGE if new_page else WD_SECTION.CONTINUOUS)
        document.paragraphs[-1].style = 'Section Break'
        set_section_columns(section, count, COLUMN_GAP)

    def caption(style, number, title):
        p = document.add_paragraph(style=style)
        if style == 'Paper Caption':
            label = '图' if zh else 'Figure'
        else:
            label = '表' if zh else 'Table'
        p.add_run(f'{label} {number}' + ('  ' if zh else '. ')).bold = True
        p.add_run(title)
        if style == 'Paper Caption':
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def title_block(title):
        document.core_properties.title = title.replace('\n',' ')
        header = document.add_paragraph(style='Title')
        side_ornament(header)
        side_ornament(header, right=True)
        heading = (title.replace('的五日','的\n五日') if zh else
                   title.replace('\n',' ').replace('and Portfolio','and\nPortfolio'))
        heading_run = header.add_run(heading)
        heading_run.font.size = Pt(20 if zh else 19.5)
        heading_run.font.color.rgb = BLACK
        header.paragraph_format.line_spacing = Pt(26)
        header.paragraph_format.space_after = Pt(13)
        name = document.add_paragraph(style='Paper Author')
        name.paragraph_format.line_spacing = Pt(18)
        name.paragraph_format.space_after = Pt(5)
        name.add_run(author).bold = True
        name.runs[0].font.size = Pt(14)
        affiliation = document.add_paragraph(style='Paper Author')
        affiliation.paragraph_format.line_spacing = Pt(17)
        affiliation.paragraph_format.space_after = Pt(9)
        if student_id:
            student_label = '学号' if zh else 'Student ID'
            identity = affiliation.add_run(f'{author_class}      {student_label} {student_id}      ')
            identity.font.size = Pt(11.5)
        else:
            affiliation.add_run('Machine Learning Investment Coursework      ').font.size = Pt(11.5)
        credit = affiliation.add_run('贡献比例 100%' if zh else 'Contribution 100%')
        credit.font.size = Pt(13)
        credit.bold = True
        credit.font.color.rgb = RGBColor.from_string('006769')
        for label, url, icon in [('GitHub', repo_url, 'github'),
                                 ('项目主页' if zh else 'Project page', site_url, 'web')]:
            link = document.add_paragraph(style='Paper Author')
            link.alignment = WD_ALIGN_PARAGRAPH.LEFT
            link.paragraph_format.line_spacing = Pt(17.5)
            link.paragraph_format.space_after = Pt(3 if icon=='github' else 1)
            link.paragraph_format.left_indent = Pt(77)
            link.paragraph_format.tab_stops.add_tab_stop(Pt(177))
            glyph = title_mark(link, icon, 11.75)
            glyph._r.get_or_add_rPr().append(xml_el('w:position', **{'w:val':'-3'}))
            tag = link.add_run('  ' + label + '\t')
            tag.bold = True
            tag.font.size = Pt(12.5)
            tag.font.color.rgb = RGBColor.from_string('123965')
            add_hyperlink_run(link, url, url)

    source = Path(__file__).with_name(f'task2_paper_{language}.txt')
    for line in source.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        op, *args = line.split('|')
        text = args[-1] if args else ''
        if op == 'title':
            title_block(text.replace('\\n','\n'))
        elif op == 'abstract':
            p = document.add_paragraph(style='Heading 1')
            # The two translations occupy nine and seven lines respectively.
            page_art(p, 'abstract-' + language, 'Abstract border', 506,
                     154 if zh else 172, 216.9 if zh else 213.3, 3)
            title_mark(p, 'rule-left', 94)
            abs_run = p.add_run(text)
            abs_run.font.size = Pt(13)
            abs_run.font.color.rgb = BLACK
            title_mark(p, 'rule-right', 94)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(15)
            p.paragraph_format.space_after = Pt(15)
        elif op == 'summary':
            p = document.add_paragraph()
            p.paragraph_format.left_indent = p.paragraph_format.right_indent = Cm(0.62)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = Pt(14.3 if zh else 12.15)
            p.paragraph_format.space_after = Pt(22 if zh else 18)
            add_rich_runs(p, text, size_pt=(9.75 if zh else 9.7))
        elif op in ('one','two','page'):
            columns(2 if op == 'two' else 1, new_page=op=='page')
        elif op == 'break':
            document.add_paragraph(style='Section Break').add_run().add_break(WD_BREAK.COLUMN)
        elif op in ('h','sub','refs'):
            document.add_paragraph(text, style='Heading 2' if op == 'sub' else 'Heading 1')
            if op == 'refs':
                for ref in REFERENCES:
                    document.add_paragraph(ref, style='Reference')
        elif op == 'p':
            p = document.add_paragraph()
            if len(args) > 1:
                p.add_run(args[0] + ('  ' if zh else ' ')).bold = True
            add_rich_runs(p, text)
        elif op == 'eq':
            p = document.add_paragraph(style='Paper Equation')
            p.add_run('\t')
            add_rich_runs(p, args[0])
            p.add_run('\t(' + args[1] + ')')
        elif op == 'fig':
            n = int(args[0])
            filename, width = FIGURES[n]
            file = assets / filename
            p = document.add_paragraph(style='Paper Graphic')
            with Image.open(file) as bitmap:
                height = width * bitmap.height / bitmap.width
            graphic = p.add_run().add_picture(str(file), width=Cm(width), height=Cm(height))
            graphic._inline.docPr.set('descr', text)
            caption('Paper Caption', n, text)
        elif op == 'table':
            n = int(args[0])
            caption('Table Caption', n, text)
            left_cols = (0,2,3) if n==1 else (0,1,2,3) if n==2 else (0,2,6) if n==7 else (0,)
            add_docx_table(document, *tables[n], FULL_W_CM, WIDTHS[n],
                           left=left_cols, highlight_rows=HIGHLIGHTS.get(n, ()))
        elif op == 'note':
            p = document.add_paragraph(style='Paper Note')
            add_rich_runs(p, text)
        else:
            raise ValueError(line)
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--author', required=True)
    parser.add_argument('--author-class', default='')
    parser.add_argument('--student-id', default='')
    parser.add_argument('--repo-url', required=True)
    parser.add_argument('--site-url', required=True)
    languages = [lang for lang in ('en','zh') if Path(__file__).with_name('task2_paper_'+lang+'.txt').exists()]
    parser.add_argument('--language', choices=languages, default='en')
    parser.add_argument('--display-tables', type=Path,
                        help='Rebuild using only the published table cells, without the private data.')
    args = parser.parse_args()
    if args.display_tables:
        values = json.loads(args.display_tables.read_text(encoding='utf-8'))
        tables = {int(k): v for k, v in values.items()}
        assert set(tables) == set(WIDTHS)
        assert all(len(row)==len(WIDTHS[k]) for k,(headers,rows) in tables.items() for row in [headers,*rows])
    else:
        tables = load_paper_tables()
    build_editable_docx(args.assets, args.output, args.author, args.author_class, args.student_id,
                        args.repo_url, args.site_url, tables, args.language)


if __name__ == '__main__':
    main()
