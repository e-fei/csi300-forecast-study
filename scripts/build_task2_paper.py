"""Build the editable two-column paper from the frozen experiment tables."""
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence'
PR = ROOT / 'private_runs'
FINAL = 'master-cutoff-20261129-a'
FULL_W_CM = 17.0
COL_W_CM = 8.125
COLUMN_GAP = Cm(0.75).twips
BLACK = RGBColor.from_string('111827')


def fmt(x: float, n: int = 2, signed: bool = False) -> str:
    s = f'{x:+,.{n}f}' if signed else f'{x:,.{n}f}'
    return s.replace('-', '−')


def load_paper_tables():
    """Load all 6 tables directly from verified frozen archives (zero manual numbers)."""
    # Table 1: 20 Point-in-time factors
    t1_headers = ['Factor family', 'Count', 'Inputs available at the signal close']
    t1_rows = [
        ['Trend & momentum', '6', '1-, 5-, 10-, and 20-session returns C(t)/C(t−k)−1; distance to 5- and 20-session price means'],
        ['Volatility & range', '6', '5- and 20-session return std. dev., intraday (H−L)/C range, close location, downside variation'],
        ['Liquidity & activity', '4', 'Log ratios of one- and five-session average volume and turnover to their 20-session means'],
        ['Market state (CSI 300)', '4', '1-, 5-, and 20-session CSI 300 index returns I(t)/I(t−k)−1 and 20-session realized volatility'],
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
    t2_headers = ['Predictor', 'MAE (CNY)', 'Median |e|', '90th pct. |e|', 'Ex-date MAE', 'MAE gain [95% CI] (×10⁻³ CNY)']
    t2_rows = []
    for k, lbl in p_labels:
        if k == 'unchanged':
            ci_str = '0.00  [reference]'
        else:
            r = unc.loc[k]
            ci_str = f"{fmt(r.improvement * 1000, 2, True)} [{fmt(r.low * 1000, 1, True)}, {fmt(r.high * 1000, 1, True)}]"
        t2_rows.append([
            lbl,
            fmt(price.loc[(k, 'all'), 'mae_yuan'], 4),
            fmt(price.loc[(k, 'all'), 'median_abs_error_yuan'], 4),
            fmt(price.loc[(k, 'all'), 'p90_abs_error_yuan'], 4),
            fmt(price.loc[(k, 'ex_action'), 'mae_yuan'], 4),
            ci_str,
        ])

    # Table 3: Prespecified V1 Formal Accounts (2025-10-10 to 2026-10-23)
    acc = pd.read_csv(PR / FINAL / 'five-accounts.csv').set_index('model')
    ranks = pd.read_csv(PR / FINAL / 'rank-scores.csv').set_index('model')
    t3_headers = ['Frozen strategy', 'End assets (CNY)', 'Net (%)', 'Excess (pp)', 'MDD (%)', 'Sharpe', 'Equity (%)', 'Costs (CNY)', 'RankIC']
    m_order = [
        ('repaired', 'LightGBM rank (primary)'),
        ('fusion', '50:50 rank blend'),
        ('master', 'MASTER rank'),
        ('price_head', 'LightGBM price rank'),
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
            ('no_market', 'w/o Market gate', 'Off', 'On'),
            ('no_peers', 'w/o Peer attention', 'On', 'Off'),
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

    # Table 6: Post-Period Exploratory Hybrid Strategies (Highlighting Star Results + 3-Year Replay)
    exp_cmp = pd.read_csv(EV / 'master-explore-20261206-e' / 'comparison.csv').set_index('model')
    hist_fix = pd.read_csv(EV / 'blend-history-fix-20261209-a' / 'comparison.csv').set_index(['year', 'model'])
    t6_headers = [
        'Strategy',
        'End assets (CNY)',
        'Net (%)',
        'Excess (pp)',
        'MDD (%)',
        'Return / MDD',
        '2022 / 2023 / 2024 (%)',
    ]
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
        calmar = r.return_pct / r.max_dd_pct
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
            fmt(calmar, 2, True),
            h_str,
        ])

    return {
        't1': (t1_headers, t1_rows),
        't2': (t2_headers, t2_rows),
        't3': (t3_headers, t3_rows),
        't4': (t4_headers, t4_rows),
        't5': (t5_headers, t5_rows),
        't6': (t6_headers, t6_rows),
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
    run = OxmlElement('w:r')
    rPr = OxmlElement('w:rPr')
    rPr.append(xml_el('w:color', **{'w:val': '1B365D'}))
    rPr.append(xml_el('w:u', **{'w:val': 'single'}))
    rPr.append(xml_el('w:sz', **{'w:val': '18'}))
    run.append(rPr)
    t = OxmlElement('w:t')
    t.text = label
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def add_docx_table(d, headers, rows, width_cm: float, weights: list, left=(0,), highlight_rows=()):
    t = d.add_table(rows=1, cols=len(headers))
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    total_w = sum(weights)
    col_widths = [Cm(w * width_cm / total_w) for w in weights]
    for col, cw in zip(t.columns, col_widths):
        col.width = cw
    margins = xml_el('w:tblCellMar')
    for side, num in [('top', 28), ('bottom', 28), ('left', 44), ('right', 44)]:
        margins.append(xml_el('w:' + side, **{'w:w': num, 'w:type': 'dxa'}))
    t._tbl.tblPr.append(margins)

    for k, row in enumerate([headers, *rows]):
        cells = t.rows[0].cells if k == 0 else t.add_row().cells
        trPr = t.rows[k]._tr.get_or_add_trPr()
        trPr.append(xml_el('w:cantSplit'))
        if k == 0:
            trPr.append(xml_el('w:tblHeader', **{'w:val': 1}))
        is_star = (k > 0) and ((k - 1) in highlight_rows)
        for i, (cell, val) in enumerate(zip(cells, row)):
            cell.width = col_widths[i]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = 'Paper Cell'
            p.paragraph_format.keep_with_next = k < len(rows)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i in left else WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(str(val))
            r.bold = (k == 0) or is_star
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
    set_typeface(style, 10.5)
    style.paragraph_format.line_spacing = Pt(13.3)
    style.paragraph_format.space_after = Pt(5)
    style.paragraph_format.widow_control = True

    for name, size, before, after in [('Title', 21, 0, 9), ('Heading 1', 13, 3, 6), ('Heading 2', 10.5, 4, 4)]:
        style = document.styles[name]
        set_typeface(style, size, True)
        paragraph = style.paragraph_format
        paragraph.space_before, paragraph.space_after = Pt(before), Pt(after)
        paragraph.line_spacing = 1.06
        paragraph.keep_with_next = True
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == 'Title' else WD_ALIGN_PARAGRAPH.LEFT
        ppr = style._element.get_or_add_pPr()
        for rule in ppr.findall(qn('w:pBdr')):
            ppr.remove(rule)

    for name, size, line, before, after in [
        ('Paper Caption', 9.2, 11, 3, 9),
        ('Table Caption', 9.2, 11, 8, 5),
        ('Paper Note', 8.8, 11, 5, 8),
        ('Paper Cell', 9.1, 11, 0, 0),
        ('Paper Graphic', 9, 10, 4, 0),
        ('Paper Author', 10.5, 13, 0, 4),
        ('Reference', 9, 11, 0, 4),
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
        if name in ('Paper Author', 'Paper Graphic'):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if name == 'Reference':
            paragraph.left_indent, paragraph.first_line_indent = Cm(0.43), Cm(-0.43)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer._p.append(xml_el('w:fldSimple', **{'w:instr': 'PAGE'}))


def build_editable_docx(assets, output, author, author_class, student_id, repo_url, site_url, tables):
    document = Document()
    configure_document(document)
    document.core_properties.title = TITLE
    document.core_properties.author = author
    document.core_properties.subject = 'Machine Learning Investment Coursework, Task 2'

    def columns(count, new_page=False):
        section = document.add_section(WD_SECTION.NEW_PAGE if new_page else WD_SECTION.CONTINUOUS)
        document.paragraphs[-1].style = 'Section Break'
        set_section_columns(section, count, COLUMN_GAP)

    def para(text, lead=''):
        paragraph = document.add_paragraph()
        if lead:
            paragraph.add_run(lead + ' ').bold = True
        paragraph.add_run(text)
        return paragraph

    def heading(text):
        return document.add_paragraph(text, style='Heading 1')

    def caption(style, label, title):
        paragraph = document.add_paragraph(style=style)
        paragraph.add_run(label + '. ').bold = True
        paragraph.add_run(title)

    def figure(number, filename, title, width=FULL_W_CM):
        file = assets / filename
        paragraph = document.add_paragraph(style='Paper Graphic')
        with Image.open(file) as bitmap:
            height = width * bitmap.height / bitmap.width
        graphic = paragraph.add_run().add_picture(str(file), width=Cm(width), height=Cm(height))
        graphic._inline.docPr.set('descr', title)
        caption('Paper Caption', f'Figure {number}', title)

    def table(number, title, widths, left=(0,), highlights=()):
        caption('Table Caption', f'Table {number}', title)
        add_docx_table(document, *tables[f't{number}'], FULL_W_CM, widths, left=left, highlight_rows=highlights)

    def note(text):
        document.add_paragraph(text, style='Paper Note')

    document.add_paragraph('Five-Day Price Prediction and Portfolio Selection\nin CSI 300 A-Shares', style='Title')
    name = document.add_paragraph(style='Paper Author')
    name.add_run(author).bold = True
    name.add_run('*').font.superscript = True
    affiliation = f'{author_class}  ·  Student ID {student_id}' if student_id else 'Machine Learning Investment Coursework'
    document.add_paragraph(affiliation, style='Paper Author')
    document.add_paragraph('* Sole author, 100% contribution', style='Paper Author')
    links = document.add_paragraph(style='Paper Author')
    links.paragraph_format.space_after = Pt(14)
    add_hyperlink_run(links, 'GitHub repository', repo_url)
    links.add_run('    ·    ')
    add_hyperlink_run(links, 'Project page', site_url)

    columns(2)
    para(
        'We compare five-session price prediction and portfolio selection for CSI 300 main-board equities using LightGBM and MASTER. '
        'Across 60,635 verified stock-days, blending their price forecasts reduces mean absolute error by CNY 0.0018 per share versus an unchanged price. '
        'The paired 95% interval spans zero. In the CNY 100,000 simulation, the primary LightGBM ranker returns −0.33% net, with 9.61% maximum drawdown '
        'and 8.49 percentage points of excess return. A post-period blend of 75% momentum and 25% LightGBM returns 9.84% with 10.00% drawdown in the formal window, '
        'then shows substantial regime variation in historical replays.',
        lead='Abstract.',
    )
    heading('1  Data and study design')
    para('A price forecast is evaluated across eligible stocks. Portfolio outcomes also depend on position limits, execution timing, and trading costs. '
         'We evaluate price error, cross-sectional ranking and net account performance under a common information cutoff.')
    para('Trend, liquidity, volatility and market-state factors follow evidence from empirical asset pricing in US and Chinese equities [5, 6]. '
         'Table 1 gives the 20 inputs. LightGBM uses the current vector and MASTER uses eight sessions of stock inputs with the current market state.')
    para('We obtain unadjusted daily prices, volume and turnover from TongdaXin [4]. Historical membership uses the last complete observation before each month. '
         'The formal universe rolls forward the 9 October 2025 membership through three effective changes and matches 252 ETF 510330 baskets and 20 CSI snapshots.')
    para('The simulated account trades Shanghai and Shenzhen main-board constituents. Eligibility requires 21 valid trailing sessions. '
         'Ricequant provides a second source for prices and limit bands. Of 62,130 main-board constituent stock-days, 104 are suspended. '
         'Cash and share entitlements enter the ledger separately.')
    columns(1)
    table(1, 'Closing-signal inputs', [3.6, 1.1, 12.3], left=(0, 2))

    heading('2  Forecast targets and estimation')
    columns(2)
    para('At signal close t, the price model predicts the five-session return C(t+5)/C(t) − 1. Applying that return to the current close gives '
         'the price forecast in yuan per share. The selection model instead estimates the centered midrank of the holding-period return from '
         'the t+1 open to the t+6 open, including cash and share entitlements.')
    para('Missing future prices and unresolved corporate actions mask the corresponding labels. Forecast eligibility is determined at the signal close. '
         'Training uses only labels realized by each cutoff. Both models fit the price and ranking tasks independently.')
    document.add_paragraph(style='Section Break').add_run().add_break(WD_BREAK.COLUMN)
    para('The formal cutoff is the close of 10 October 2025. The first orders can execute on 13 October 2025, and model parameters remain frozen throughout the simulation.')
    para('We compare price errors against an unchanged-price baseline and ridge regression. For selection, 20-day momentum is the rule-based benchmark. The CSI 300 Total Return Index supplies the benchmark for portfolio excess return.')

    columns(1)
    columns(1, new_page=True)
    figure(1, 'fig2_master_original.png', 'MASTER architecture (Li et al. [2], Fig. 2).')
    columns(2)
    para('Histograms summarize the 20 features. The tree splits the leaf with the largest loss reduction at each step (Figure 2). '
         'Both regressors use squared loss, 80 rounds, learning rate 0.035, at most 15 leaves and at least 300 observations '
         'per leaf. The L2 penalty is 10 and the seed is 73.', lead='LightGBM.')
    para('The current four market factors gate 16 stock factors at each of eight timesteps (Figure 1). Width 256, four temporal heads and '
         'two peer heads feed a time-pooling layer and linear decoder. We reuse the authors’ MIT-licensed network core (de8f5855) '
         'and supply our own date loader, masks and targets.', lead='MASTER.')
    para('Two A800-SXM4-80GB GPUs ran 120 fits across three historical windows, four module settings, five seeds and two targets. Fitting ends '
         'in September of the preceding year. Fourth-quarter validation selects the epoch. Scaling and lag imputation use training statistics.')
    figure(2, 'fig1_lgb_original.png', 'Tree growth (LightGBM documentation [1], MIT).', COL_W_CM * 0.78)
    para('The cutoff refits use the median historical best epoch for each seed and objective. They use 492,872 price labels and 490,746 rank labels. '
         'We average seed forecasts in yuan for price and average same-day percentiles for ranking.')
    columns(1)
    figure(3, 'fig3_price_forecast.png', 'Five-session price forecasts and errors.', FULL_W_CM * 0.95)
    table(2, 'Five-session price error (CNY per share)', [3.15, 1.8, 2.0, 2.15, 2.3, 5.6], highlights=(4,))

    columns(1, new_page=True)
    heading('3  Execution and formal-period results')
    columns(2)
    para('Accounts start with CNY 100,000 on 10 October 2025. Every five sessions they retain eligible holdings in the top 20, replace at most two '
         'discretionary exits, and fill from the top 10. The equity budget scales inversely with trailing 20-session H00300 volatility [8]. '
         'Each target position uses one tenth of the budget.')
    para('Orders reserve prior-close cash and free slots. Purchases use 100-share lots and respect T+1, suspensions and published price limits. '
         'Costs include 3 bp commission (CNY 5 minimum), 5 bp slippage, transfer fees, sell-side stamp duty and dividend tax [7].')
    para('On 60,635 priced stock-days, the equal-weight forecast gains CNY 0.0018 MAE over unchanged prices. The 95% interval [−0.0061, 0.0092] uses '
         '2,000 circular resamples of 10 signal dates. The ex-date subset in Table 2 covers 2,070 stock-days.')
    para('The first three formal account results were disclosed before MASTER and the blend predictions were locked. The MASTER refit settings came from historical validation.')
    para('Qlib 0.9.7 [3] independently reproduces mean daily Spearman rank correlation and compounded drawdown. A separate ledger reconciles '
         '1,260 closing balances and 1,512 orders to the cent.')
    para('The primary LightGBM ranker scores the highest RankIC (0.0722). It finishes at CNY 99,674.69 and beats the price-return ranker by 4.56 percentage points.')
    para('The 50:50 blend has the smallest drawdown (8.77%). Pure momentum is the only original strategy to grow capital and also has the largest strategy drawdown (18.66%).')

    columns(1)
    figure(4, 'fig4_frozen_accounts.png', 'Net assets, drawdown, exposure and costs for the frozen strategies.')
    table(3, 'Frozen strategies, 10 October 2025 to 23 October 2026',
          [4.05, 2.2, 1.45, 1.65, 1.45, 1.25, 1.4, 1.85, 1.7], highlights=(0, 1))
    note('Excess return is relative to the CSI 300 Total Return Index (H00300). MDD is maximum drawdown. Sharpe uses annualized daily returns and a zero risk-free rate.')
    columns(1, new_page=True)
    heading('4  Drawdown attribution and robustness')
    columns(2)
    para('The main account declines from CNY 101,813.84 on 27 October 2025 to CNY 92,030.60 on 30 June 2026. The CNY 9,783.24 decline includes '
         'CNY 1,989.41 in frictions across 195 orders and 32 execution dates. Stock 600036 contributes the largest loss, CNY 1,247.33.')
    para('On 14 January 2026 the account buys 100 shares of 600600 and 200 of 002352 after their previous-day ranks of two and three. '
         'Four fills cost CNY 44.86. Closing assets are CNY 97,308.27, down CNY 763.86 for the day.')
    figure(5, 'fig5_drawdown_replay.png', 'Peak-to-trough loss attribution, LightGBM rank.', COL_W_CM)
    columns(1)
    figure(6, 'fig6_historical_ablations.png', 'Historical model ablation and execution sensitivity.')
    table(4, 'MASTER module ablation (mean daily RankIC)', [5.6, 1.75, 1.75, 2.6, 2.6, 2.7], highlights=(0,))
    table(5, 'Historical net return (%) by execution rule', [4.85, 4.05, 4.05, 4.05])
    note('Each cell shows five-session base / double commissions and slippage / ten-session base costs.')
    columns(2)
    para('Market gating and peer attention have mixed effects. In 2022, both single removals raise RankIC. In 2024, the full model outperforms both.')
    para('Higher costs reduce all nine matched returns by 2.04–4.81 pp. Limiting LightGBM to two rank exits raises its 2023 return from 7.71% to 26.44%. '
         'Across 137 matched MASTER rebalances, replacements average −0.119 pp after cost.')
    para('Truncating raw inputs on six formal signal dates reproduces all 1,473 checked prices, scores and ranks. Historical comparisons reset capital to CNY 100,000 each year.')

    columns(1)
    columns(1, new_page=True)
    heading('5  Post-period exploration')
    figure(7, 'fig7_exploratory_hybrids.png', 'Hybrid portfolios and historical replays.')
    table(6, 'Exploratory account outcomes', [4.9, 2.25, 1.4, 1.55, 1.45, 1.4, 4.05], left=(0,), highlights=(0, 1, 2))
    note('Two-way blends weight 20-day momentum at 75%. † Halves the equity budget when the trailing 20-day index return is negative. A dash marks unavailable replays.')
    columns(2)
    para('We chose these specifications after observing the formal results. Adding 25% LightGBM gives 9.84% net with 10.00% drawdown. '
         'The extended MASTER and low-volatility blends earn 8.71% and 8.47%, with drawdowns of 8.39% and 8.47%.')
    para('In the corrected historical replays, the LightGBM blend loses 23.18% in 2022. The low-volatility blend gains 12.35% in 2023 and 28.62% in 2024. '
         'Both results use the same portfolio rules and annual capital reset.')
    heading('6  Conclusion')
    para('A target aligned to trading decisions improves LightGBM portfolio results relative to sorting by predicted price return. The price-error gain '
         'remains uncertain. Opening quotes cannot establish queue priority or price impact, and the post-period hybrids require prospective evaluation.')
    heading('References')
    for ref in REFERENCES:
        document.add_paragraph(ref, style='Reference')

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
    args = parser.parse_args()
    build_editable_docx(args.assets, args.output, args.author, args.author_class, args.student_id,
                        args.repo_url, args.site_url, load_paper_tables())


if __name__ == '__main__':
    main()
