"""Build the 7-page two-column top-venue conference report (camera-ready HTML/PDF and editable two-column DOCX) from frozen ledgers."""
import argparse
import html as html_lib
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence'
PR = ROOT / 'private_runs'
FINAL = 'master-cutoff-20261129-a'
FULL_W_CM = 17.8
COL_W_CM = 8.55
BLACK = RGBColor.from_string('111827')


def fmt(x: float, n: int = 2, signed: bool = False) -> str:
    s = f'{x:+,.{n}f}' if signed else f'{x:,.{n}f}'
    return s.replace('-', '−')


def load_paper_tables():
    """Load all 6 tables directly from verified frozen archives (zero manual numbers)."""
    # Table 1: 20 Point-in-time factors
    t1_headers = ['Economic family', 'Count', 'Representative point-in-time constructions (signal close t)']
    t1_rows = [
        ['Trend & momentum', '6', '1-, 5-, 10-, and 20-session returns C(t)/C(t−k)−1; distance to 5- and 20-session price means'],
        ['Volatility & range', '6', '5- and 20-session return std. dev., intraday (H−L)/C range, close location, downside variation'],
        ['Liquidity & activity', '4', 'Log ratios of share volume and CNY turnover to trailing 20-session means; volume volatility'],
        ['Market state (CSI 300)', '4', '1-, 5-, and 20-session CSI 300 index returns I(t)/I(t−k)−1 and 20-session realized volatility'],
    ]

    # Table 2: Five-session closing-price error + 95% block bootstrap CI
    price = pd.read_csv(PR / FINAL / 'five-day-price.csv').set_index(['model', 'subset'])
    unc = pd.read_csv(EV / 'paper-20261210-a' / 'price-uncertainty.csv').set_index('model')
    p_labels = [
        ('unchanged', 'No-change baseline'),
        ('ridge', 'Ridge regression'),
        ('lightgbm', 'LightGBM regressor'),
        ('master', 'MASTER (5-seed mean)'),
        ('fusion', '50:50 tree–MASTER blend'),
    ]
    t2_headers = ['Predictor', 'MAE (CNY)', 'Median |e|', '90th pct. |e|', 'Ex-date MAE¹', 'ΔMAE vs. no chg. [95% CI] (×10⁻³)']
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
    t3_headers = ['Prespecified V1 account', 'End assets (CNY)', 'Net (%)', 'Excess (pp)', 'MDD (%)', 'Sharpe', 'Exp. (%)', 'Costs (CNY)', 'RankIC']
    m_order = [
        ('repaired', 'LightGBM rank (primary)'),
        ('fusion', '50:50 tree–MASTER rank blend'),
        ('master', 'MASTER rank (5-seed ensemble)'),
        ('price_head', 'LightGBM price-return rank¹'),
        ('momentum20', '20-day momentum rule'),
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
        'CSI 300 Total Return (H00300)',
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
    t5_headers = ['Ranker (5d / 2×cost / 10d)', '2022 (%)', '2023 (%)', '2024 (%)']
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
            ('mom75_lowvol25', '75% Mom + 25% LowVol'),
        ]
    ]

    # Table 6: Post-Period Exploratory Hybrid Strategies (Highlighting Star Results + 3-Year Replay)
    exp_cmp = pd.read_csv(EV / 'master-explore-20261206-e' / 'comparison.csv').set_index('model')
    hist_fix = pd.read_csv(EV / 'blend-history-fix-20261209-a' / 'comparison.csv').set_index(['year', 'model'])
    t6_headers = [
        'Post-period exploratory specification',
        'End assets (CNY)',
        'Net (%)',
        'Excess (pp)',
        'MDD (%)',
        'Ret/MDD',
        '2022 / 2023 / 2024 replay (%)',
    ]
    exp_order = [
        ('lgb_mom75', '★ 25% LightGBM + 75% Momentum', True),
        ('master12_mom75', '★ 25% Extended MASTER (12-ep) + 75% Momentum', False),
        ('mom75_lowvol25', '★ 75% Momentum + 25% Low Volatility', True),
        ('mom75_lowvol25_bearhalf', '75% Momentum + 25% Low Vol. (bear half-risk)', True),
        ('master12_mom75_bearhalf', '25% Extended MASTER + 75% Mom. (bear half-risk)', False),
        ('lgb_mom75_bearhalf', '25% LightGBM + 75% Mom. (bear half-risk)', True),
        ('momentum20', 'Pure 20-day Momentum (reference)', True),
        ('tri_mom50_lgb25_master25', '50% Momentum + 25% LGB + 25% MASTER', False),
        ('mom75_lowdown25', '75% Momentum + 25% Low Downside Vol.', False),
    ]
    t6_rows = []
    for k, lbl, has_hist in exp_order:
        r = exp_cmp.loc[k]
        calmar = r.return_pct / r.max_dd_pct
        if has_hist:
            h_str = ' / '.join(fmt(hist_fix.loc[(y, k), 'return_pct'], 1, True) for y in (2022, 2023, 2024))
        else:
            h_str = 'formal-cutoff weight only'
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


def html_table(caption_num: int, title: str, note_text: str, headers: list, rows: list, left_cols=(0,), highlight_rows=(), foot_text: str = '') -> str:
    ths = ''.join(
        f'<th class="{"al" if i in left_cols else "ar"}">{html_lib.escape(str(h))}</th>'
        for i, h in enumerate(headers)
    )
    trs = []
    for r_idx, row in enumerate(rows):
        cls = ' class="star-row"' if r_idx in highlight_rows else ''
        tds = ''.join(
            f'<td class="{"al" if i in left_cols else "ar"}">{html_lib.escape(str(v))}</td>'
            for i, v in enumerate(row)
        )
        trs.append(f'<tr{cls}>{tds}</tr>')
    foot = f'<div class="tbl-foot">{html_lib.escape(foot_text)}</div>' if foot_text else ''
    return f"""
    <div class="table-wrap">
      <div class="caption tbl-cap"><b>Table {caption_num}.</b> {html_lib.escape(title)} <span>{html_lib.escape(note_text)}</span></div>
      <table class="booktabs">
        <thead><tr>{ths}</tr></thead>
        <tbody>{''.join(trs)}</tbody>
      </table>
      {foot}
    </div>
    """


def build_camera_html(assets: Path, html_out: Path, author: str, author_class: str, student_id: str, repo_url: str, site_url: str, tables: dict, public_mode: bool = False):
    """Generate exact 7-page AAAI/ICML two-column A4 camera-ready HTML (1 CSS px = 1 PDF pt = 1/72 inch; A4 = 595.28 x 841.89)."""
    rel_assets = assets.resolve().as_uri()
    repo_disp = repo_url.removeprefix('https://')
    site_disp = site_url.removeprefix('https://')
    affil_line = (
        ''
        if public_mode
        else f'<div class="author-affil">{html_lib.escape(author_class)} &nbsp;&middot;&nbsp; Student ID {html_lib.escape(student_id)}</div>'
    )

    t1_html = html_table(
        1,
        'Point-in-time information set observable at signal close t.',
        'C denotes unadjusted stock close, H/L intraday high/low, and I the CSI 300 price index.',
        *tables['t1'],
        left_cols=(0, 2),
        foot_text='All 20 stock and market inputs use trailing observations up to session t. LightGBM consumes the current 20-dimensional vector; MASTER consumes an 8-session × 16-factor stock tensor gated by the 4 market-state indicators.',
    )

    t2_html = html_table(
        2,
        'Five-session unadjusted closing-price forecast accuracy across 60,635 verified stock-days (247 signal dates).',
        'Errors are in CNY per share; positive ΔMAE favors the model over the unchanged-price baseline.',
        *tables['t2'],
        left_cols=(0,),
        highlight_rows=(4,),
        foot_text='¹ Evaluated on the 2,070 stock-days whose five-session forecast horizon crosses a dividend or split ex-date. Block-bootstrap 95% confidence intervals use 2,000 circular resamples of 10 consecutive signal dates (seed 20261129).',
    )

    t3_html = html_table(
        3,
        'Prespecified V1 blind accounts over the formal evaluation window (10 October 2025 – 23 October 2026, 252 trading sessions).',
        'Initial capital is CNY 100,000. Excess return is against CSI 300 Total Return (H00300). Sharpe is annualized (rf = 0).',
        *tables['t3'],
        left_cols=(0,),
        highlight_rows=(0, 1, 4),
        foot_text='¹ Ranks eligible stocks directly by predicted five-session close-to-close return C_hat(t+5)/C(t)−1 rather than the tradable t+1 to t+6 open-to-open holding return. Qlib 0.9.7 independently reproduced RankIC and compounded MDD within 10⁻⁹.',
    )

    t4_html = html_table(
        4,
        'MASTER 2×2 module ablation RankIC (5-seed ensembles).',
        '120 fits across 2022–2024 on two NVIDIA A800 GPUs.',
        *tables['t4'],
        left_cols=(0,),
        highlight_rows=(0,),
    )

    t5_html = html_table(
        5,
        'Historical net return (%) under cost & interval stress.',
        'Entries show: 5-day base / 2× cost / 10-day base (CNY 100k annual reset).',
        *tables['t5'],
        left_cols=(0,),
    )

    t6_html = html_table(
        6,
        'Post-period exploratory hybrid strategies on the formal period (2025-10-10 – 2026-10-23) and corrected 3-year historical replays.',
        'Evaluated after observing V1 formal outcomes (non-blind exploration); all 9 formal and 15 historical ledgers reconciled to 0.00 CNY.',
        *tables['t6'],
        left_cols=(0, 6),
        highlight_rows=(0, 1, 2),
        foot_text='★ Highlighted hybrid candidates combine 75% 20-session momentum percentile with 25% repaired LightGBM rank, 25% 12-epoch seed-0 MASTER rank, or 25% trailing low-volatility rank. Bear half-risk halves the equity budget when 20-day index return is negative.',
    )

    running_hdr = f"""
    <div class="run-hdr">
      <span>Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares</span>
      <span>{html_lib.escape(author)}</span>
    </div>
    """

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares</title>
<style>
  /* In WKWebView.createPDF, 1 CSS px === 1 PDF point (1/72 in). ISO A4 = 595.28 x 841.89 PDF pt. */
  @page {{
    size: 595.28px 841.89px;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 595.28px;
    background: #ffffff;
    color: #111827;
    font-family: "Times New Roman", Times, "Songti SC", serif;
    font-size: 8.85px;
    line-height: 1.255;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }}
  .paper-page {{
    width: 595.28px;
    height: 841.89px;
    padding: 30px 38px 32px 38px;
    position: relative;
    overflow: hidden;
    background: #ffffff;
    display: flex;
    flex-direction: column;
  }}
  .page-inner {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    gap: 6px;
  }}
  .float-bottom {{
    margin-top: auto;
  }}
  .run-hdr {{
    display: flex;
    justify-content: space-between;
    font-size: 7.4px;
    color: #475569;
    border-bottom: 0.5px solid #94A3B8;
    padding-bottom: 2.5px;
    margin-bottom: 7px;
    letter-spacing: 0.01em;
  }}
  .page-num {{
    position: absolute;
    bottom: 15px;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 8.2px;
    color: #334155;
    font-variant-numeric: tabular-nums;
  }}
  /* Title & Author Block (AAAI / ICML Camera-Ready Style) */
  .title-block {{
    text-align: center;
    border-top: 2.0px solid #0F172A;
    border-bottom: 0.75px solid #0F172A;
    padding: 8px 6px 7px 6px;
    margin-bottom: 7px;
  }}
  .paper-title {{
    font-size: 15.6px;
    font-weight: 700;
    line-height: 1.16;
    color: #0F172A;
    letter-spacing: -0.01em;
    margin-bottom: 5px;
  }}
  .author-name {{
    font-size: 10.6px;
    font-weight: 700;
    color: #0F172A;
  }}
  .author-affil {{
    font-size: 8.5px;
    color: #334155;
    margin-top: 1.5px;
  }}
  .author-note {{
    font-size: 8.0px;
    color: #475569;
    margin-top: 1px;
  }}
  .author-links {{
    margin-top: 3.5px;
    font-size: 8.1px;
    display: flex;
    justify-content: center;
    gap: 16px;
  }}
  .author-links a {{
    color: #1B365D;
    text-decoration: underline;
    text-underline-offset: 1.5px;
  }}
  /* Abstract Box */
  .abstract-box {{
    margin: 0 14px 8px 14px;
    padding: 6px 9px;
    background: #F8FAFC;
    border-left: 2.0px solid #1B365D;
    font-size: 8.35px;
    line-height: 1.24;
    text-align: justify;
    hyphens: auto;
  }}
  .abstract-title {{
    font-weight: 700;
    color: #0F172A;
    text-transform: uppercase;
    font-size: 7.8px;
    letter-spacing: 0.06em;
    margin-right: 4px;
  }}
  /* Two-Column Grid & Flowing Columns */
  .two-col {{
    column-count: 2;
    column-gap: 15px;
    column-fill: balance;
    text-align: justify;
    hyphens: auto;
  }}
  .two-col-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 15px;
    align-items: start;
    text-align: justify;
    hyphens: auto;
  }}
  h2 {{
    font-size: 10.1px;
    font-weight: 700;
    color: #0F172A;
    margin: 5.5px 0 2.5px 0;
    border-bottom: 0.45px solid #CBD5E1;
    padding-bottom: 1.2px;
    break-after: avoid;
    text-align: left;
  }}
  h2.first-h2 {{ margin-top: 0; }}
  h3 {{
    font-size: 9.1px;
    font-weight: 700;
    color: #1E293B;
    margin: 4.5px 0 2px 0;
    break-after: avoid;
    text-align: left;
  }}
  p {{
    margin-bottom: 3.8px;
  }}
  p.tight {{ margin-bottom: 2.8px; }}
  /* Display Equations */
  .eq {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 3px 0 3.5px 0;
    padding: 2px 4px;
    font-size: 8.65px;
    background: #FFFFFF;
  }}
  .eq-math {{
    flex: 1;
    text-align: center;
    font-family: "Times New Roman", "STIXGeneral", serif;
  }}
  .eq-num {{
    font-size: 8.2px;
    color: #334155;
    margin-left: 6px;
  }}
  i.m {{ font-style: italic; }}
  span.op {{ font-style: normal; }}
  /* Figures & Booktabs Tables */
  .fig-full {{
    width: 100%;
    margin-bottom: 5.5px;
  }}
  .fig-col {{
    width: 100%;
    margin: 3px 0 4.5px 0;
    break-inside: avoid;
  }}
  .fig-full img, .fig-col img {{
    display: block;
    width: 100%;
    height: auto;
  }}
  .caption {{
    font-size: 7.65px;
    line-height: 1.20;
    color: #1E293B;
    text-align: justify;
    margin-top: 2.5px;
  }}
  .caption b {{ color: #0F172A; }}
  .caption span {{ color: #334155; }}
  .tbl-cap {{
    margin-top: 0;
    margin-bottom: 2px;
  }}
  .table-wrap {{
    width: 100%;
    margin: 3px 0 5px 0;
    break-inside: avoid;
  }}
  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    border-top: 1.1px solid #0F172A;
    border-bottom: 1.1px solid #0F172A;
    font-size: 7.45px;
    line-height: 1.16;
    font-variant-numeric: tabular-nums;
  }}
  table.booktabs thead tr {{
    border-bottom: 0.6px solid #334155;
  }}
  table.booktabs th {{
    font-weight: 700;
    color: #0F172A;
    padding: 2.2px 2.8px;
    white-space: nowrap;
  }}
  table.booktabs td {{
    padding: 1.85px 2.8px;
    color: #1E293B;
  }}
  table.booktabs tbody tr.star-row {{
    background: #F0F7FF;
    font-weight: 700;
  }}
  table.booktabs tbody tr.star-row td {{
    color: #0F172A;
  }}
  .al {{ text-align: left; }}
  .ar {{ text-align: right; white-space: nowrap; }}
  .tbl-foot {{
    font-size: 6.95px;
    line-height: 1.16;
    color: #475569;
    margin-top: 1.8px;
    text-align: justify;
  }}
  .callout-card {{
    background: #F8FAFC;
    border: 0.6px solid #CBD5E1;
    border-left: 2.0px solid #16695B;
    padding: 4px 6px;
    margin: 3.5px 0 4.5px 0;
    font-size: 8.0px;
    line-height: 1.21;
  }}
  .ref-list {{
    font-size: 7.45px;
    line-height: 1.18;
    color: #1E293B;
  }}
  .ref-item {{
    padding-left: 12px;
    text-indent: -12px;
    margin-bottom: 2px;
    text-align: left;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<section class="paper-page">
  <div class="page-inner">
    <div>
      <div class="title-block">
        <div class="paper-title">Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares</div>
        <div class="author-name">{html_lib.escape(author)}<sup>*</sup></div>
        {affil_line}
        <div class="author-note"><sup>*</sup>Sole author. Contribution: 100%.</div>
        <div class="author-links">
          <span><b>Code:</b> <a href="{html_lib.escape(repo_url)}">{html_lib.escape(repo_disp)}</a></span>
          <span><b>Project Page:</b> <a href="{html_lib.escape(site_url)}">{html_lib.escape(site_disp)}</a></span>
        </div>
      </div>

      <div class="abstract-box">
        <span class="abstract-title">Abstract.</span>
        A model that accurately ranks cross-sectional winners in a falling equity market can still lose absolute capital after transaction frictions, while a trend rule that grows capital may suffer severe late-cycle drawdowns. We investigate this tension on point-in-time eligible Shanghai and Shenzhen main-board constituents of the CSI 300 Index using gradient-boosted decision trees (LightGBM) and a market-guided stock Transformer (MASTER). Under an expanding-window cutoff ending 10 October 2025, independent parameters are fitted for two distinct objectives: unadjusted five-session closing prices in CNY and executable open-to-open five-session holding-period return ranks. Across 60,635 verified stock-days in the formal window (10 October 2025 to 23 October 2026), an equal-weight tree–Transformer forecast attains a mean absolute price error of CNY 1.8430 per share versus CNY 1.8448 for an unchanged-price baseline, with a paired 95% block-bootstrap interval [−0.0061, +0.0092] CNY spanning zero. In a CNY 100,000 lot-constrained account simulation reconciled to the cent, the prespecified LightGBM ranker achieves a mean daily RankIC of 0.0722 and finishes at −0.33% net (+8.49 percentage points above the −8.82% CSI 300 Total Return Index) while capping maximum drawdown at 9.61% (8.77% for the 50:50 tree–MASTER blend, versus 19.23% for the benchmark and 18.66% for 20-day momentum at +8.59%). Post-period exploratory analysis further reveals that hybridizing 75% cross-sectional momentum with 25% learned ranking or low-volatility filtering resolves this trade-off in the formal window—reaching <b>+9.84% net return (10.00% MDD)</b> with LightGBM, <b>+8.71% (8.39% MDD)</b> with extended-epoch MASTER, and <b>+8.47% (8.47% MDD)</b> with low volatility—while three-year historical replays (2022–2024) clarify their regime sensitivity.
      </div>

      <div class="two-col">
        <h2 class="first-h2">1 &nbsp; Research Question and Data</h2>
        <p>Quantitative equity investment requires satisfying three distinct criteria simultaneously: forecasting future asset prices, generating net capital appreciation above a dividend-inclusive benchmark, and constraining peak-to-trough drawdown. In real markets, these objectives reward different statistical properties. Point-level price accuracy weights every eligible stock across all sessions, whereas a realistic CNY 100,000 retail account concentrates capital into at most ten names, trades in 100-share board lots under T+1 settlement and daily price limits, and pays minimum per-order commissions plus stamp duty and slippage. Evaluating machine learning methods solely by regression loss or idealized frictionless portfolios therefore obscures whether signals survive execution.</p>
        <p>Empirical asset pricing studies in US and Chinese equity markets—notably Gu, Kelly, and Xiu [5] and Leippold, Wang, and Zhou [6]—identify price trend, return volatility, liquidity turnover, and aggregate market state as primary signal families. We construct an auditable 20-factor daily panel representing these four families (Table 1) and evaluate two contrasting model paradigms under identical point-in-time information cutoffs and execution frictions: LightGBM [1], which partitions tabular factor values via leaf-wise histogram trees, and MASTER [2], an AAAI 2024 market-guided Transformer that couples intra-stock temporal attention with inter-stock peer attention.</p>

        <h3>1.1 &nbsp; Point-in-Time Universe and Market Data</h3>
        <p>To prevent survivorship and look-ahead bias, we parse unadjusted daily open, high, low, close, share volume, and CNY turnover directly from the TongdaXin binary archive [4] and cross-verify prices, halts, and statutory price limits against the Ricequant daily bundle. Historical CSI 300 membership uses the last complete constituent snapshot preceding each month. Over the 252-session formal investment window (10 October 2025 to 23 October 2026), we roll forward the 9 October 2025 full constituent weight file through three effective CSI announcements—including the 19 October 2026 ad-hoc replacement of Cinda Securities by Salubris. The resulting daily membership lists match all 252 ChinaAMC CSI 300 ETF (510330) creation/redemption baskets and 20 additional official weight snapshots without discrepancy.</p>
        <p>Assuming a standard individual account without pre-existing ChiNext or STAR Market permissions, trading is restricted to Shanghai and Shenzhen main-board CSI 300 members with at least 21 consecutive valid trailing sessions. Across 62,130 main-board constituent stock-days in the formal period, 104 are suspended; the remaining 62,026 carry corroborated unadjusted quotes and valid daily limit bands. Cash dividends, bonus shares, and ex-dates enter our accounting ledger separately on record dates, allowing direct price evaluation against unadjusted screen quotes without double-counting payouts.</p>
      </div>
    </div>

    <div class="float-bottom">{t1_html}</div>
  </div>
  <div class="page-num">1</div>
</section>

<!-- ==================== PAGE 2 ==================== -->
<section class="paper-page">
  {running_hdr}
  <div class="page-inner">
    <div class="fig-full">
      <img src="{rel_assets}/fig2_master_original.png" alt="Original MASTER architecture from Li et al. AAAI 2024" style="max-height:125px; object-fit:contain;">
      <div class="caption"><b>Figure 1.</b> Architecture of the Market-Guided Stock Transformer (MASTER), <i>reproduced from Figure 2 of Li et al. [2] (AAAI 2024)</i>. Market state vector <i class="m">m<sub>&tau;</sub></i> dynamically rescales raw stock features via a temperature-controlled softmax gate (Step 1) prior to intra-stock temporal self-attention (Step 2), inter-stock cross-sectional attention (Step 3), temporal attention pooling (Step 4), and linear decoding (Step 5). In our study, separate MASTER networks are trained from scratch for five-session price return and open-to-open holding rank.</div>
    </div>

    <div class="two-col-grid">
      <div>
        <h2 class="first-h2">2 &nbsp; Targets and Model Architectures</h2>
        <p>Because closing signals at session <i class="m">t</i> cannot execute at session <i class="m">t</i>’s already-elapsed close, price forecasting and portfolio selection require distinct mathematical targets. For five-session price prediction, each regressor estimates the unadjusted close-to-close relative change and maps it to CNY per share:</p>
        <div class="eq">
          <div class="eq-math"><i class="m">r<sub>i,t</sub></i><sup>close</sup> = <i class="m">C<sub>i,t+5</sub> / C<sub>i,t</sub></i> &minus; 1, &nbsp;&nbsp; <i class="m">&Ccirc;<sub>i,t+5</sub></i> = <i class="m">C<sub>i,t</sub></i> [1 + <i class="m">f<sub>p</sub></i>(<i class="m">X<sub>i,t</sub></i>)].</div>
          <div class="eq-num">(1)</div>
        </div>
        <p>Conversely, the portfolio selection model targets the executable five-session holding return from buying at the <i class="m">t</i>+1 open and marking at the <i class="m">t</i>+6 open, inclusive of cash dividends <i class="m">D</i> and split/bonus share multipliers <i class="m">A</i> accrued over the holding interval:</p>
        <div class="eq">
          <div class="eq-math"><i class="m">r<sub>i,t</sub></i><sup>hold</sup> = (<i class="m">O<sub>i,t+6</sub> A<sub>i,t+1:&thinsp;t+6</sub></i> + <i class="m">D<sub>i,t+1:&thinsp;t+6</sub></i>) / <i class="m">O<sub>i,t+1</sub></i> &minus; 1.</div>
          <div class="eq-num">(2)</div>
        </div>
        <p>To stabilize cross-sectional supervision across turbulent market regimes, the ranking target is transformed within each session <i class="m">t</i> into a centered midrank percentile <i class="m">y<sub>i,t</sub></i><sup>rank</sup> = <span class="op">midrank</span><sub><i class="m">t</i></sub>(<i class="m">r<sub>i,t</sub></i><sup>hold</sup>)/<i class="m">N<sub>t</sub></i> &minus; 0.5 &isin; (&minus;0.5, 0.5). Missing future quotes or unresolved corporate actions mask a label during training and scoring, but every stock eligible at close <i class="m">t</i> receives an out-of-sample prediction.</p>

        <h3>2.1 &nbsp; Leaf-Wise GBDT vs. Market-Guided Attention</h3>
        <p><b>LightGBM [1].</b> Rather than expanding all tree nodes at the same depth (level-wise), LightGBM buckets continuous factors into discrete histograms and splits the single leaf across the tree that yields the largest variance reduction (Figure 2). This asymmetric leaf-wise growth captures conditional factor interactions—such as price momentum conditioned on low turnover volatility—with high sample efficiency while controlling overfitting on noisy daily returns via leaf-count and minimum-sample constraints. Both price and ranking regressors fit 80 trees under squared loss with learning rate 0.035, at most 15 leaves, at least 300 stock-days per leaf, L2 penalty 10, and seed 73.</p>
        <p><b>MASTER [2].</b> Tree splits operate on a single day’s tabular summary and treat stocks independently. MASTER instead ingests an 8-session &times; 16-factor sequence <i class="m">x<sub>i,&tau;</sub></i> for every eligible stock on day <i class="m">t</i> alongside the latest 4-dimensional market vector <i class="m">m<sub>t</sub></i> (Figure 1). A shared market-guided gate rescales feature channels dynamically across market regimes:</p>
        <div class="eq">
          <div class="eq-math"><i class="m">x&#771;<sub>i,&tau;</sub></i> = <i class="m">x<sub>i,&tau;</sub></i> &odot; [<i class="m">d<sub>x</sub></i> &middot; <span class="op">softmax</span>(<i class="m">W<sub>g</sub> m<sub>t</sub> / &beta;</i>)], &nbsp;&nbsp; <i class="m">&beta;</i> = 5.</div>
          <div class="eq-num">(3)</div>
        </div>
      </div>

      <div>
        <div class="fig-col">
          <img src="{rel_assets}/fig1_lgb_original.png" alt="Official LightGBM level-wise vs leaf-wise tree growth diagrams">
          <div class="caption"><b>Figure 2.</b> Tree expansion strategies in GBDT, <i>reproduced from the official LightGBM documentation of Ke et al. [1] (MIT License)</i>: (a) conventional level-wise splitting versus (b) LightGBM leaf-wise (best-first) splitting, regularized in our pipeline by <code>num_leaves=15</code> and <code>min_data_in_leaf=300</code>.</div>
        </div>

        <p>Gated inputs are projected to width 256 with positional encodings, processed by 4-head intra-stock temporal attention and 2-head inter-stock peer attention across the day’s eligible universe, pooled temporally, and decoded to a scalar prediction. We reuse the authors’ MIT-licensed network core (revision <code>de8f5855</code>) with our own point-in-time loader, training-mean lag imputation, and &plusmn;5<i class="m">&sigma;</i> training-set clipping, avoiding upstream preprocessed pickles where validation processor mismatches were previously reported.</p>

        <h3>2.2 &nbsp; Expanding-Window Training and A800 Compute</h3>
        <p>Historical development uses three expanding-window folds starting January 2018 to test calendar years 2022, 2023, and 2024. For each test year, fitting ends in September of the prior year and Q4 selects the early-stopping epoch, purging any 5-session label crossing split boundaries. Across 3 years &times; 4 ablation configurations &times; 5 seeds &times; 2 objectives, we executed <b>120 independent neural fits</b> (679 total epochs) on two <b>NVIDIA A800-SXM4-80GB</b> GPUs (averaging 14.54 s/epoch at width 256, 37–39% GPU utilization, and 731 MiB peak VRAM), using Adam (lr = 10<sup>&minus;5</sup>, dropout 0.5, gradient clip 1.0, max 8 epochs, patience 2) with one full daily cross-section per update.</p>
        <p>For the formal 10 October 2025 cutoff, each full-MASTER seed uses the median best epoch from its three historical folds (price epochs 4/5/5/3/3; rank epochs 4/7/3/4/4), totaling 42 epochs across 10 fits on 492,872 realized price labels and 490,746 rank labels. No label maturing after the 10 October 2025 close enters training. Five seed price forecasts are averaged in CNY; five rank outputs are converted to daily percentiles before averaging. The prespecified 50:50 fusion weights LightGBM and MASTER equally. Truncating raw market archives on six formal dates (including three index-change dates, 1,473 stock-days) reproduced every issued price, score, and rank bit-for-bit.</p>
      </div>
    </div>
  </div>
  <div class="page-num">2</div>
</section>

<!-- ==================== PAGE 3 ==================== -->
<section class="paper-page">
  {running_hdr}
  <div class="page-inner">
    <div class="fig-full">
      <img src="{rel_assets}/fig3_price_forecast.png" alt="Five-day price forecasts, block-bootstrap MAE gain, and error profile">
      <div class="caption"><b>Figure 3.</b> Five-session closing-price evaluation across the formal period (60,635 verified stock-days). <b>(a)</b> Realized unadjusted close versus five-session LightGBM forecast aligned to target dates on development example China Merchants Bank (<code>600036.SH</code>), with signed CNY forecast error below. <b>(b)</b> Full-universe paired MAE reduction over the unchanged-price baseline with 95% circular block-bootstrap intervals (2,000 resamples of 10 consecutive signal dates). <b>(c)</b> Median, overall MAE, ex-date action MAE, and 90th-percentile absolute error across predictors.</div>
    </div>

    {t2_html}

    <div class="two-col">
      <h2 class="first-h2">3 &nbsp; Execution Protocol and Price Forecasts</h2>
      <h3>3.1 &nbsp; From Closing Signals to Executable Orders</h3>
      <p>Every simulated formal account begins at the close of 10 October 2025 with CNY 100,000 in cash and holds model parameters frozen through 23 October 2026 (first executable open: 13 October 2025; 51 scheduled five-session rebalance decisions). Following Novy-Marx and Velikov [7], we mitigate turnover via an entry/retention buffer: at each rebalance close, eligible existing holdings ranked within the top 20 are retained, at most two lower-ranked discretionary holdings are rotated out, ineligible names exit mandatorily, and open slots are filled from the top 10 ranked candidates (ties broken deterministically by stock code).</p>
      <p>To control drawdown without leverage, aggregate equity exposure scales inversely with recent market turbulence in the spirit of Moreira and Muir [8]. Letting <i class="m">&sigma;&#770;<sub>t,20</sub></i> denote the trailing 20-session return standard deviation of the CSI 300 Total Return Index (H00300) and <i class="m">&sigma;</i><sub>med</sub><sup>train</sup> its pre-cutoff training median, the target stock budget is:</p>
      <div class="eq">
        <div class="eq-math"><i class="m">w<sub>t</sub></i> = <span class="op">min</span>(1, &nbsp;<i class="m">&sigma;</i><sub>med</sub><sup>train</sup> / <i class="m">&sigma;&#770;<sub>t,20</sub></i>), &nbsp;&nbsp; <i class="m">B<sub>t</sub></i><sup>slot</sup> = (<i class="m">w<sub>t</sub> / 10</i>) &middot; <span class="op">NAV</span><sub><i class="m">t</i></sub>.</div>
        <div class="eq-num">(4)</div>
      </div>
      <p>Crucially, buy orders at the <i class="m">t</i>+1 open may only draw upon settled cash and free slots already available at close <i class="m">t</i>; proceeds from same-open sales cannot pre-fund concurrent purchases, and each buy order reserves fees plus a conservative 110%-of-prior-close price buffer in 100-share board lots. Suspensions, missing limit quotes, or opening at limit-up (for buys) or limit-down (for sells) block execution without intraday hindsight backfill. Executed trades incur 3 basis points (bp) commission subject to a CNY 5 minimum per filled order, 5 bp one-way price slippage, statutory exchange transfer fees, sell-side stamp duty, and dividend withholding tax. Period-end holdings are valued at the 23 October 2026 close without forced liquidation.</p>

      <h3>3.2 &nbsp; Five-Session Closing-Price Forecast Results</h3>
      <p>Across 252 signal closes, the pipeline issued 61,895 stock-day forecasts, of which 60,635 matured within the formal window on non-halted sessions with corroborated TongdaXin and Ricequant closes (1,220 end-of-window forecasts mature after 23 October 2026 and 40 encountered halts). Table 2 and Figure 3 evaluate all five price predictors on identical observations.</p>
      <p>At a five-session horizon, daily A-share price levels behave nearly as a martingale with fat-tailed jump shocks: median absolute error is roughly CNY 0.45 per share, whereas 90th-percentile errors approach CNY 3.87 and corporate-action ex-date windows (2,070 stock-days) elevate MAE above CNY 2.11. Both LightGBM (CNY 1.8437) and the 50:50 tree–MASTER blend (CNY 1.8430) achieve slightly lower overall MAE than predicting no price change (CNY 1.8448), while LightGBM achieves the lowest ex-date MAE (CNY 2.1152) and blend achieves the lowest median error (CNY 0.4457). For example, on 10 October 2025, LightGBM predicted CNY 40.06 for China Merchants Bank on 17 October against a signal close of CNY 40.18 and realized close of CNY 41.59. Nevertheless, accounting for cross-sectional correlation within trading dates via 10-date circular block resampling shows that the blend’s paired MAE gain of +0.0018 CNY/share carries a 95% confidence interval of [&minus;0.0061, +0.0092] CNY—spanning zero for all four models. Point-level price error alone is too noisy to guarantee portfolio profitability, motivating direct cross-sectional ranking evaluation.</p>
    </div>
  </div>
  <div class="page-num">3</div>
</section>

<!-- ==================== PAGE 4 ==================== -->
<section class="paper-page">
  {running_hdr}
  <div class="page-inner">
    <div class="fig-full">
      <img src="{rel_assets}/fig4_frozen_accounts.png" alt="Prespecified V1 blind accounts NAV, drawdown, exposure, and costs">
      <div class="caption"><b>Figure 4.</b> Prespecified V1 blind accounts over the formal evaluation window (10 October 2025 – 23 October 2026, CNY 100,000 initial capital). <b>(a)</b> Daily net asset values after all commissions, taxes, and slippage; pink shading denotes the primary LightGBM rank peak-to-trough drawdown interval. <b>(b)</b> Running percentage drawdowns relative to prior peaks. <b>(c)</b> Five-session moving average of realized equity weight under inverse-volatility targeting. <b>(d)</b> Realized cumulative transaction frictions and dividend taxes across the five accounts.</div>
    </div>

    {t3_html}

    <div class="two-col">
      <h2 class="first-h2">4 &nbsp; Prespecified Investment Performance</h2>
      <p>Table 3 and Figure 4 report the five prespecified V1 accounts alongside the dividend-inclusive CSI 300 Total Return benchmark (H00300). All 1,260 daily closing balances and 1,512 order records across the five accounts reconciled with zero cent discrepancy against an independent integer-cent audit engine, and Microsoft Qlib 0.9.7 [3] independently reproduced every account’s daily RankIC and compounded maximum drawdown within 10<sup>&minus;9</sup>.</p>
      <p>Three core empirical findings emerge from the blind formal test:</p>
      <p><b>1. Ranking skill vs. falling-market beta.</b> Over the 252 sessions, the CSI 300 price index fell &minus;11.08% and the dividend-inclusive H00300 index fell &minus;8.82% with a 19.23% maximum drawdown. Our prespecified primary strategy, <b>LightGBM rank</b>, attained the highest mean daily cross-sectional RankIC (<b>0.0722</b> across 246 scoreable dates, 60,369 stock-days) and outperformed H00300 by <b>+8.49 percentage points</b>, ending at CNY 99,674.69 (&minus;0.33% net). The <b>50:50 tree–MASTER rank blend</b> preserved virtually full capital at CNY 99,959.36 (&minus;0.04% net, <b>+8.78 pp</b> excess, positive Sharpe +0.034) while achieving the shallowest maximum drawdown of all frozen accounts at <b>8.77%</b>—less than half the benchmark’s 19.23% peak-to-trough loss.</p>
      <p><b>2. Tradable open-to-open labels beat price-change sorting.</b> Comparing <i>LightGBM rank</i> (&minus;0.33% net, 9.61% MDD, RankIC 0.0722) against <i>LightGBM price</i> (&minus;4.89% net, 14.39% MDD, RankIC 0.0072)—which applies the exact same execution engine to predicted close-to-close returns <i class="m">&Ccirc;<sub>t+5</sub>/C<sub>t</sub></i>&minus;1—demonstrates a <b>+4.56 pp net return gain</b> and <b>4.78 pp drawdown reduction</b> from aligning supervision with executable <i class="m">t</i>+1-to-<i class="m">t</i>+6 open-to-open returns and daily rank percentiles.</p>
      <p><b>3. Concentration vs. equal-weighted RankIC, and retail cost drag.</b> Remarkably, the simple 20-day momentum rule achieved a slightly negative full-universe RankIC (&minus;0.0083) yet was the sole prespecified account to grow net capital (+8.59%, CNY 108,586.41, Sharpe 0.479). This divergence occurs because RankIC weights all ~246 daily stocks equally, whereas momentum concentrated its top-10 slots (averaging 57.9% equity exposure due to high-price board-lot rounding on 75 below-one-lot orders) into persistent multi-month sector leaders during the spring–summer 2026 rally—at the cost of a severe <b>18.66% maximum drawdown</b> when trends reversed from June to October 2026. Meanwhile, small-account frictions weighed heavily on active rankers: across 310–312 filled orders (~878%–905% one-way turnover), the CNY 5 minimum commission bound on every trade (CNY 1,550–1,560 in commissions alone, ~CNY 3,228–3,282 total frictions, or ~3.25% of initial capital). Adding realized frictions back to MASTER’s ending balance yields CNY 99,768.30, showing that trading costs accounted for 93.3% of MASTER’s net loss.</p>
    </div>
  </div>
  <div class="page-num">4</div>
</section>

<!-- ==================== PAGE 5 ==================== -->
<section class="paper-page">
  {running_hdr}
  <div class="page-inner">
    <div class="two-col-grid">
      <div>
        <h2 class="first-h2">4.1 &nbsp; Order-Level Drawdown Replay</h2>
        <p>As an auditable diagnostic module beyond black-box summary metrics, we built an interactive ledger replay tracing every daily balance in the primary LightGBM account’s maximum drawdown back to prior-close rankings, order sizing, rejections, fees, and stock-level cash flows. The primary account peaked at CNY 101,813.84 on 27 October 2025 and troughed at CNY 92,030.60 on 30 June 2026 (&minus;9.61%, &minus;CNY 9,783.24 net), remaining slightly below that peak at period end.</p>

        <div class="fig-col">
          <img src="{rel_assets}/fig5_drawdown_replay.png" alt="Peak-to-trough drawdown waterfall attribution">
          <div class="caption"><b>Figure 5.</b> Cent-exact stock and friction waterfall attribution of the primary LightGBM account’s peak-to-trough drawdown (27 October 2025 – 30 June 2026, &minus;CNY 9,783.24 across 32 execution dates and 195 filled orders).</div>
        </div>

        <p>Figure 5 decomposes the exact CNY 9,783.24 decline across all 50 stocks held during the eight-month interval: marking ending minus starting market values, adding sales and dividends, and subtracting purchases and CNY 1,989.41 in transaction costs reconciles to 0.00 cent. Financial and cyclical reversals led individual losses, headed by <code>600036.SH</code> (&minus;CNY 1,247.33 net), <code>601059.SH</code> (&minus;CNY 1,125.46), <code>601607.SH</code> (&minus;CNY 932.82), and <code>601728.SH</code> (&minus;CNY 900.78), partially offset by gains in <code>601018.SH</code> (+CNY 1,396.96) and <code>600905.SH</code> (+CNY 848.77).</p>
        <p>Tracing the worst execution day by percentage drop—<b>14 January 2026</b> (&minus;0.78%, &minus;CNY 763.86)—illustrates end-to-end auditability: the frozen 13 January close ranked <code>600600.SH</code> second and <code>002352.SZ</code> third; at the 14 January open, the engine bought 100 and 200 shares using prior-close settled cash and rotated out two laggards across four fills costing CNY 44.86, closing with CNY 33,948.27 cash and CNY 63,360.00 in equities (CNY 97,308.27 total).</p>

        <h2>5 &nbsp; Historical Ablations &amp; Robustness</h2>
        <h3>5.1 &nbsp; Transformer Modules, Factor Groups &amp; Seeds</h3>
        <p>To isolate what MASTER’s architectural components contribute before touching the formal period, we crossed market-guided gating (On/Off, setting gate multipliers to 1) with cross-stock peer attention (On/Off, restricting attention to self) across 2022, 2023, and 2024 using identical splits and five seeds (Table 4). Full MASTER achieved positive mean daily RankIC in every year—0.0366 [0.0007, 0.0731], 0.0547 [0.0237, 0.0845], and 0.0893 [0.0409, 0.1350]—generating historical net account returns of &minus;17.29%, +9.07%, and +26.13%. Architectural gains are regime-dependent: in the 2024 rally, both modules improve RankIC with a positive +0.0063 interaction, whereas in the 2022 bear market, simpler un-gated or stock-local variants scored slightly higher (+0.0434 and +0.0398), reflecting overfitting risk when macro correlations shift.</p>
      </div>

      <div>
        {t4_html}

        <p>In paired feature-group ablations on LightGBM across 2022–2024, removing the six <i>Trend</i> factors consistently degraded RankIC in every year (&minus;0.0113, &minus;0.0320, and &minus;0.0041), confirming cross-sectional trend persistence as the most indispensable tabular input family. Initialization randomness also matters for deep models: replaying the five individual MASTER seeds separately over the formal window (accounting for the mandatory 19 October 2026 Cinda-to-CICC 0.5210 share-swap receivable under both integer-rounding bounds) yielded ending balances between CNY 94,548 and CNY 99,187; Seed 0 lost the least (&minus;0.81% to &minus;0.84%), Seed 1 had the highest RankIC (0.0604), and Seed 4 had the lowest price MAE (CNY 1.8352). Reporting the locked 5-seed ensemble avoids cherry-picking lucky initializations.</p>

        <h3>5.2 &nbsp; Execution Cost, Horizon &amp; Turnover Buffer</h3>
        <p>We replayed 27 historical accounts (6,534 daily closes, 6,727 orders, 0.00 cent reconciliation error) across 2022–2024 to test execution sensitivity under (i) doubled commissions (6 bp, CNY 10 minimum) and doubled slippage (10 bp), and (ii) slower 10-session rebalancing (Table 5). Doubling trading frictions reduced annual net returns across all nine model-years by <b>2.04 to 4.81 pp</b>. Ten-session rebalancing cushioned MASTER in 2022 (+6.91 pp by halving turnover) and lifted 2024 returns (+27.3% for MASTER, +33.0% for Momentum+LowVol), but cost LightGBM 11.56 pp in 2023 (+26.4% &rarr; +14.9%) where five-day signals decayed rapidly.</p>

        {t5_html}

        <p>A separate 36-account portfolio policy ablation crossing exposure rules (full, static, dynamic volatility-targeted) with exit caps revealed that limiting discretionary rank exits to at most two names per rebalance is critical for small accounts: under dynamic exposure, the two-exit cap lifted LightGBM’s 2023 net return from <b>+7.71% to +26.44%</b> (slashing one-way turnover from 1,656% to 951% and frictions from CNY 5,551 to CNY 3,811) and improved 2024 net return from +32.96% to +35.65%.</p>

        <h3>5.3 &nbsp; Did MASTER Replacements Cover Their Costs?</h3>
        <p>Matching actual filled purchases of newly entered stocks against concurrent rank-based sales across 137 valid historical rebalance dates (out of 147 scheduled) directly tests marginal trade value. Weighting five-session forward gross returns by filled notional and deducting realized two-way cost rates (~0.33%–0.45%), MASTER’s net replacement spread was +0.416 pp in 2022, &minus;0.316 pp in 2023, and &minus;0.330 pp in 2024 (&minus;0.119 pp pooled; positive on 61/137 dates). Thus, MASTER’s strong 2023–2024 account gains came primarily from retaining high-ranked winners via the top-20 buffer rather than frequent marginal swaps.</p>
      </div>
    </div>
  </div>
  <div class="page-num">5</div>
</section>

<!-- ==================== PAGE 6 ==================== -->
<section class="paper-page">
  {running_hdr}
  <div class="page-inner">
    <div class="fig-full">
      <img src="{rel_assets}/fig6_historical_ablations.png" alt="Historical MASTER 2x2 ablation, cost/horizon stress, and turnover exit cap">
      <div class="caption"><b>Figure 6.</b> Multi-year historical validation and execution robustness across 2022, 2023, and 2024 (CNY 100,000 annual resets). <b>(a)</b> MASTER 2&times;2 architectural ablation daily RankIC across 120 A800 GPU fits, with 95% block-bootstrap error bars on the full 5-seed ensemble. <b>(b)</b> Net annual return sensitivity to doubled commissions/slippage and 10-session rebalancing for LightGBM (solid) and MASTER (dotted). <b>(c)</b> Effect of the V1 two-exit turnover buffer versus uncapped rank exits on LightGBM net returns and annual turnover.</div>
    </div>

    <div class="two-col">
      <h2 class="first-h2">6 &nbsp; Post-Period Exploratory Hybrid Strategies</h2>
      <p>The blind V1 results exposed a striking complementarity: learned multi-factor rankers (LightGBM and MASTER) cut peak-to-trough drawdown in half (8.77%–9.61% vs. 19.23% benchmark) by filtering overextended names, yet lacked enough trend persistence to grow absolute capital in a &minus;8.82% market; conversely, pure 20-day momentum captured +8.59% net growth but suffered an 18.66% late-period crash. Following our pre-registered governance protocol, we retained all V1 blind results intact and conducted a clearly demarcated <b>post-period exploratory study</b> using the same frozen 10 October 2025 training cutoff and cent-audited execution engine.</p>
      <p>First, testing whether MASTER had underfit under the conservative 3–7 epoch historical budget, extending Seed-0 ranking MSE training to 12 epochs on the same pre-cutoff pack lifted formal RankIC to 0.0570 and improved standalone return from &minus;3.47% to &minus;2.73% (8-epoch pairwise ranking loss reached &minus;1.92%, RankIC 0.0485). Next, we evaluated nine disciplined hybrid percentile combinations blending 20-day momentum (75%) with learned ML rankings or trailing low-volatility filters (25%), alongside bear-regime half-risk variants that halve the equity budget whenever trailing 20-session CSI 300 return is negative.</p>
      <p>Table 6 highlights three standout hybrid portfolios on the formal period:</p>
      <div class="callout-card">
        <b>Key Exploratory Hybrid Outcomes (10 Oct 2025 – 23 Oct 2026):</b><br>
        &bull; <b>25% LightGBM + 75% Momentum:</b> Ends at <b>CNY 109,836.05 (+9.84% net, +18.65 pp excess over H00300)</b> while cutting maximum drawdown from 18.66% to <b>10.00%</b> (recovered by 2 March 2026).<br>
        &bull; <b>25% Extended MASTER + 75% Momentum:</b> Ends at <b>CNY 108,710.29 (+8.71% net, +17.53 pp excess)</b>, surpassing pure momentum while slashing maximum drawdown by 55% to <b>8.39%</b> (Return/MDD = 1.04).<br>
        &bull; <b>75% Momentum + 25% Low Volatility:</b> Ends at <b>CNY 108,467.44 (+8.47% net, +17.28 pp excess)</b> with an <b>8.47%</b> drawdown—and just <b>7.21% MDD (+5.90% net)</b> under the bear-market half-risk filter.
      </div>
    </div>

    <div class="float-bottom">{t6_html}</div>
  </div>
  <div class="page-num">6</div>
</section>

<!-- ==================== PAGE 7 ==================== -->
<section class="paper-page">
  {running_hdr}
  <div class="page-inner">
    <div class="fig-full">
      <img src="{rel_assets}/fig7_exploratory_hybrids.png" alt="Exploratory hybrid wealth curves, risk-return frontier, and 3-year historical replay">
      <div class="caption"><b>Figure 7.</b> Post-period exploratory hybrid strategies versus pure momentum, frozen ML baselines, and CSI 300 Total Return. <b>(a)</b> Formal-window daily wealth trajectories (10 October 2025 – 23 October 2026, CNY 100,000 start), demonstrating how 25% LightGBM (+9.84%), extended MASTER (+8.71%), or low-volatility (+8.47%) rank overlays arrest the late-2026 momentum reversal. <b>(b)</b> Formal risk–return frontier highlighting the 46%–55% drawdown compression into the upper-left high-efficiency region (green zone). <b>(c)</b> Independent 2022–2024 historical out-of-sample replays using the corrected repaired-tree rankings.</div>
    </div>

    <div class="two-col">
      <p>Figure 7 illustrates why these 75:25 hybrids shift the portfolio onto a markedly superior risk–return frontier. During the February–June 2026 upswing, retaining a 75% momentum anchor allows all three hybrids to participate in leading main-board trends, climbing above CNY 115,000; when high-beta momentum leaders collapsed between late June and October 2026, the 25% cross-sectional valuation/quality tilt from LightGBM, extended MASTER, or trailing low volatility rotated the top-10 portfolio out of overheated names early, preserving gains near CNY 108,500–109,800.</p>
      <p><b>Multi-year historical qualification.</b> Because these hybrid weights were selected after inspecting formal-period outcomes, they represent exploratory post-hoc evidence rather than blind out-of-sample generalization. Replaying the exact same specifications across 2022, 2023, and 2024 from CNY 100,000 each year (Table 6 and Figure 7c, after auditing and fixing an input-column mismatch so the repaired tree is used consistently across all years) reveals crucial structural differences. Pure 20-day momentum lost money in all three prior calendar years (&minus;34.2%, &minus;6.3%, and &minus;3.1%). Overlaying 25% LightGBM improved upon pure momentum in every historical year (+11.0 pp in 2022, +5.6 pp in 2023, +21.0 pp in 2024), yet still lost &minus;23.18% in the 2022 bear market unless paired with the bear half-risk filter (&minus;6.94% net, 10.67% MDD). Most notably, the parsimonious <b>75% Momentum + 25% Low Volatility</b> rule generalized strongly across historical regimes—delivering <b>+12.35% (11.48% MDD) in 2023</b> and <b>+28.62% (9.78% MDD) in 2024</b>, while its bear half-risk variant capped 2022 losses at &minus;8.60% (9.81% MDD vs. 27.14% benchmark MDD).</p>

      <h2>7 &nbsp; Conclusions and Limitations</h2>
      <p>This study built an end-to-end, point-in-time machine learning investment pipeline on CSI 300 main-board equities integrating TongdaXin/Ricequant market archives, dual-target LightGBM and MASTER architectures, A800 GPU ablation matrices, Qlib cross-verification, and cent-exact order accounting. Three takeaways stand out:</p>
      <p class="tight">1. <b>Forecast horizon vs. tradable ranking:</b> Five-day CNY price regressions yield statistically insignificant MAE gains over a random walk (&Delta;MAE +0.0018 CNY, 95% CI spanning zero), whereas training directly on executable <i class="m">t</i>+1-to-<i class="m">t</i>+6 open-to-open return ranks produces robust cross-sectional sorting (LightGBM RankIC 0.0722) and improves net portfolio return by +4.56 pp over price-return sorting.</p>
      <p class="tight">2. <b>Blind defensive alpha vs. retail frictions:</b> In a &minus;8.82% market, prespecified V1 LightGBM (&minus;0.33%) and 50:50 LightGBM–MASTER (&minus;0.04%, 8.77% MDD) beat the dividend-inclusive benchmark by +8.49 to +8.78 pp while halving drawdown, with minimum CNY 5 commissions and turnover buffers governing net profitability.</p>
      <p class="tight">3. <b>Hybrid trend–ML synergy:</b> Post-period exploration demonstrates that anchoring 75% cross-sectional momentum with 25% LightGBM (+9.84%), extended MASTER (+8.71%, 8.39% MDD), or low volatility (+8.47%) achieves strong absolute growth alongside controlled ~8%–10% drawdowns, meriting prospective testing on post-October-2026 data.</p>
      <p><b>Simulation boundaries.</b> Daily opening-price execution cannot model intraday limit-order queue priority or price impact beyond our 5–10 bp slippage stress tests. Furthermore, the first three V1 account outcomes were unsealed prior to executing the final locked MASTER CPU cutoff fits, and Section 6 hybrids are explicitly post-hoc explorations. Raw vendor market archives remain private per licensing rules; all custom code, configs, synthetic verification tests (121 passing), and aggregate tables are publicly archived.</p>

      <h2>References</h2>
      <div class="ref-list">
        <div class="ref-item">[1] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. In <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 30, pp. 3146–3154, 2017. Official tree diagrams: <code>github.com/microsoft/LightGBM</code> (MIT).</div>
        <div class="ref-item">[2] T. Li, Z. Liu, Y. Shen, X. Wang, H. Chen, and S. Huang. MASTER: Market-Guided Stock Transformer for Stock Price Forecasting. In <i>Proc. AAAI Conference on Artificial Intelligence</i>, vol. 38(1), pp. 162–170, 2024. doi:10.1609/aaai.v38i1.27767.</div>
        <div class="ref-item">[3] X. Yang, W. Liu, D. Zhou, J. Bian, and T.-Y. Liu. Qlib: An AI-Oriented Quantitative Investment Platform. <i>arXiv:2009.11189</i>, 2020 (verified with <code>pyqlib==0.9.7</code>).</div>
        <div class="ref-item">[4] TongdaXin Shanghai/Shenzhen Daily Archive (<code>tdx.com.cn</code>, Nov 2026), corroborated with Ricequant Nov 2026 bundle, CSI Index announcements, and ChinaAMC ETF 510330 baskets.</div>
        <div class="ref-item">[5] S. Gu, B. Kelly, and D. Xiu. Empirical Asset Pricing via Machine Learning. <i>Review of Financial Studies</i>, 33(5):2223–2273, 2020.</div>
        <div class="ref-item">[6] M. Leippold, Q. Wang, and W. Zhou. Machine Learning in the Chinese Stock Market. <i>Journal of Financial Economics</i>, 145(2):64–82, 2022.</div>
        <div class="ref-item">[7] R. Novy-Marx and M. Velikov. A Taxonomy of Anomalies and Their Trading Costs. <i>Review of Financial Studies</i>, 29(1):104–147, 2016.</div>
        <div class="ref-item">[8] A. Moreira and T. Muir. Volatility-Managed Portfolios. <i>Journal of Finance</i>, 72(4):1611–1644, 2017.</div>
      </div>
    </div>
  </div>
  <div class="page-num">7</div>
</section>

</body>
</html>
"""
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(doc_html, encoding='utf-8')


# ==================== SYNCHRONIZED TWO-COLUMN EDITABLE DOCX ====================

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
    r_lbl = paragraph.add_run(label + ' ')
    r_lbl.bold = True
    r_lbl.font.size = Pt(8.8)
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    rPr = OxmlElement('w:rPr')
    rPr.append(xml_el('w:color', **{'w:val': '1B365D'}))
    rPr.append(xml_el('w:u', **{'w:val': 'single'}))
    rPr.append(xml_el('w:sz', **{'w:val': '18'}))
    run.append(rPr)
    t = OxmlElement('w:t')
    t.text = url.removeprefix('https://')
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
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i in left else WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(str(val))
            r.bold = (k == 0) or is_star
            tcPr = cell._tc.get_or_add_tcPr()
            if is_star:
                tcPr.append(xml_el('w:shd', **{'w:val': 'clear', 'w:color': 'auto', 'w:fill': 'F0F7FF'}))
            if k == 0 or k == len(rows):
                border = xml_el('w:tcBorders')
                if k == 0:
                    border.append(xml_el('w:top', **{'w:val': 'single', 'w:sz': 10, 'w:color': '0F172A'}))
                border.append(xml_el('w:bottom', **{'w:val': 'single', 'w:sz': 6 if k == 0 else 10, 'w:color': '334155'}))
                tcPr.append(border)
    return t


def build_editable_docx(assets: Path, output: Path, author: str, author_class: str, student_id: str, repo_url: str, site_url: str, tables: dict):
    d = Document()
    s0 = d.sections[0]
    s0.page_width = Cm(21.0)
    s0.page_height = Cm(29.7)
    s0.left_margin = s0.right_margin = Cm(1.6)
    s0.top_margin = Cm(1.5)
    s0.bottom_margin = Cm(1.6)
    s0.footer_distance = Cm(0.75)
    set_section_columns(s0, 1)

    normal = d.styles['Normal']
    set_typeface(normal, 9.4)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(3.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, sz, top, bottom in [('Title', 16.5, 0, 4), ('Heading 1', 10.8, 5, 2.5), ('Heading 2', 9.6, 4, 2)]:
        st = d.styles[name]
        set_typeface(st, sz, True)
        pf = st.paragraph_format
        pf.space_before = Pt(top)
        pf.space_after = Pt(bottom)
        pf.line_spacing = 1.08
        pf.keep_with_next = True
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == 'Title' else WD_ALIGN_PARAGRAPH.LEFT
        pPr = st._element.get_or_add_pPr()
        for n in list(pPr):
            if n.tag == qn('w:pBdr'):
                pPr.remove(n)

    for name, sz, sp, bef, aft in [
        ('Paper Caption', 8.2, 1.08, 2.5, 3),
        ('Paper Note', 7.6, 1.06, 1.5, 3.5),
        ('Paper Cell', 8.0, 1.04, 0, 0),
        ('Paper Graphic', 8.5, 1.0, 2, 1),
        ('Paper Author', 10.0, 1.08, 1, 2),
        ('Reference', 8.0, 1.06, 0, 2),
    ]:
        st = d.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = normal
        set_typeface(st, sz)
        pf = st.paragraph_format
        pf.line_spacing = sp
        pf.space_before = Pt(bef)
        pf.space_after = Pt(aft)
        if name in ('Paper Author', 'Paper Graphic'):
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if name == 'Reference':
            pf.left_indent = Cm(0.45)
            pf.first_line_indent = Cm(-0.45)
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT

    footer = s0.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer._p.append(xml_el('w:fldSimple', **{'w:instr': 'PAGE'}))

    d.core_properties.title = 'Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares'
    d.core_properties.subject = 'Machine Learning Investment Coursework, Task 2'
    d.core_properties.author = author

    def switch_cols(n_cols: int):
        sec = d.add_section(WD_SECTION.CONTINUOUS)
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(1.6)
        sec.top_margin = Cm(1.5)
        sec.bottom_margin = Cm(1.6)
        set_section_columns(sec, n_cols, 340)
        return sec

    def cap(num: int, title: str, detail: str = '', kind: str = 'Figure'):
        p = d.add_paragraph(style='Paper Caption')
        r = p.add_run(f'{kind} {num}. ')
        r.bold = True
        p.add_run(title + (' ' + detail if detail else ''))
        return p

    def pic(filename: str, width_cm: float, alt: str):
        p = d.add_paragraph(style='Paper Graphic')
        img = p.add_run().add_picture(str(assets / filename), width=Cm(width_cm))
        img._inline.docPr.set('descr', alt)

    # Full-width Title, Author & Abstract
    d.add_paragraph('Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares', style='Title')
    p_name = d.add_paragraph(style='Paper Author')
    p_name.add_run(author).bold = True
    p_name.add_run('*').font.superscript = True
    p_aff = d.add_paragraph(style='Paper Author')
    p_aff.add_run(f'{author_class}   ·   Student ID {student_id}   ·   *Sole author (Contribution: 100%)').font.size = Pt(8.8)
    p_lnk = d.add_paragraph(style='Paper Author')
    add_hyperlink_run(p_lnk, 'Code:', repo_url)
    p_lnk.add_run('      ')
    add_hyperlink_run(p_lnk, 'Project Page:', site_url)
    p_lnk.paragraph_format.space_after = Pt(5)

    p_abs = d.add_paragraph(style='Normal')
    p_abs.paragraph_format.left_indent = p_abs.paragraph_format.right_indent = Cm(0.8)
    p_abs.add_run('Abstract. ').bold = True
    p_abs.add_run(
        'A model that accurately ranks cross-sectional winners in a falling equity market can still lose absolute capital after transaction frictions, '
        'while a trend rule that grows capital may suffer severe late-cycle drawdowns. We investigate this tension on point-in-time eligible Shanghai and '
        'Shenzhen main-board constituents of the CSI 300 Index using LightGBM and a market-guided stock Transformer (MASTER). Under an expanding-window '
        'cutoff ending 10 October 2025, independent parameters are fitted for five-session closing prices in CNY and executable open-to-open five-session '
        'holding-period return ranks. Across 60,635 verified stock-days (10 October 2025 to 23 October 2026), an equal-weight tree–Transformer forecast attains '
        'an MAE of CNY 1.8430 versus CNY 1.8448 for unchanged prices (95% block CI [−0.0061, +0.0092] CNY). In a CNY 100,000 lot-constrained simulation, '
        'the prespecified LightGBM ranker achieves RankIC 0.0722 and returns −0.33% net (+8.49 pp above the −8.82% CSI 300 Total Return Index) with a 9.61% '
        'maximum drawdown (8.77% for the 50:50 blend vs. 19.23% benchmark and 18.66% for 20-day momentum at +8.59%). Post-period exploratory hybrids '
        'combining 75% momentum with 25% LightGBM, extended MASTER, or low volatility achieve +9.84% (10.00% MDD), +8.71% (8.39% MDD), and +8.47% '
        '(8.47% MDD), respectively, qualified via 2022–2024 historical replays.'
    )

    # Two-column Section 1
    switch_cols(2)
    d.add_paragraph('1   Research Question and Data', style='Heading 1')
    d.add_paragraph(
        'Quantitative equity investment requires satisfying three criteria simultaneously: forecasting future prices, generating net capital appreciation '
        'above a dividend-inclusive benchmark, and constraining peak-to-trough drawdown. Following Gu, Kelly, and Xiu [5] and Leippold, Wang, and Zhou [6], '
        'we construct an auditable 20-factor daily panel spanning trend, volatility, liquidity, and market state (Table 1) to compare LightGBM [1] and MASTER [2].'
    )
    d.add_paragraph('1.1   Point-in-Time Universe and Market Data', style='Heading 2')
    d.add_paragraph(
        'We parse unadjusted daily quotes from TongdaXin [4] and cross-verify price limits, halts, and entitlements against Ricequant, CSI notices, '
        'and all 252 ETF 510330 baskets. Across 62,130 main-board constituent stock-days in the formal period, 104 are suspended and 62,026 carry corroborated quotes.'
    )

    switch_cols(1)
    cap(1, 'Point-in-time information set observable at signal close t.', 'C denotes unadjusted stock close and I the CSI 300 price index.', 'Table')
    add_docx_table(d, *tables['t1'], FULL_W_CM, [3.2, 1.1, 13.5], left=(0, 2))
    pic('fig2_master_original.png', FULL_W_CM, 'Original MASTER architecture reproduced from Li et al. AAAI 2024')
    cap(1, 'MASTER architecture, reproduced with attribution from Figure 2 of Li et al. [2] (AAAI 2024).', 'Separate networks are fitted from scratch for five-session price return and open-to-open holding rank.')

    switch_cols(2)
    d.add_paragraph('2   Targets and Model Architectures', style='Heading 1')
    d.add_paragraph(
        'At session t, the price regressor predicts r_close = C(t+5)/C(t) − 1 and C_hat(t+5) = C(t)[1 + f_p(X_t)]. '
        'The selection regressor targets the executable open-to-open holding return from t+1 open to t+6 open inclusive of cash and share entitlements, '
        'transformed into daily centered midrank percentiles.'
    )
    pic('fig1_lgb_original.png', COL_W_CM, 'Official LightGBM level-wise vs leaf-wise tree growth diagrams')
    cap(2, 'Tree growth strategies, reproduced from official LightGBM documentation of Ke et al. [1] (MIT License).')
    d.add_paragraph('2.1   Leaf-Wise GBDT vs. Market-Guided Attention', style='Heading 2')
    d.add_paragraph(
        'LightGBM [1] fits 80 leaf-wise histogram trees (lr 0.035, 15 leaves, min 300 observations/leaf, L2=10, seed 73). '
        'MASTER [2] gates 8×16 stock sequences via 4 market factors (softmax temperature β=5, width 256, 4-head temporal and 2-head peer attention, MIT core de8f5855).'
    )
    d.add_paragraph('2.2   Expanding-Window Training and A800 Compute', style='Heading 2')
    d.add_paragraph(
        'Two NVIDIA A800-SXM4-80GB GPUs executed 120 expanding-window fits across 2022–2024 (14.54 s/epoch, 731 MiB VRAM). '
        'Formal 10 October 2025 cutoff retraining used median historical best epochs across 492,872 realized price labels and 490,746 rank labels.'
    )

    switch_cols(1)
    pic('fig3_price_forecast.png', FULL_W_CM, 'Five-session price forecast tracking, paired block-bootstrap intervals, and error quantiles')
    cap(3, 'Five-session closing-price evaluation (60,635 verified stock-days).', '(a) Stock 600036.SH tracking and error; (b) 95% block-bootstrap MAE gain; (c) error profile.')
    cap(2, 'Five-session unadjusted closing-price error across 60,635 verified stock-days.', 'Positive ΔMAE favors the model.', 'Table')
    add_docx_table(d, *tables['t2'], FULL_W_CM, [3.5, 2.0, 2.0, 2.1, 2.2, 4.0], left=(0,), highlight_rows=(4,))

    switch_cols(2)
    d.add_paragraph('3   Execution Protocol and Price Forecasts', style='Heading 1')
    d.add_paragraph(
        'Accounts start with CNY 100,000 on 10 October 2025, rebalance every five sessions (retain top 20, cap discretionary rank exits at 2, fill from top 10), '
        'scale equity budget via inverse trailing 20-session H00300 volatility, reserve prior-close cash in 100-share lots, and pay 3 bp commission (CNY 5 floor), '
        '5 bp slippage, stamp duty, transfer fees, and dividend tax. Across 60,635 priced stock-days, the 50:50 blend improves MAE by +0.0018 CNY/share '
        '(95% block CI [−0.0061, +0.0092] CNY spanning zero).'
    )

    switch_cols(1)
    pic('fig4_frozen_accounts.png', FULL_W_CM, 'Prespecified V1 blind accounts NAV, drawdown, exposure, and realized costs')
    cap(4, 'Prespecified V1 blind accounts over the formal evaluation window (10 October 2025 – 23 October 2026).')
    cap(3, 'Prespecified V1 blind accounts (CNY 100,000 start, 252 trading sessions).', 'Reconciled to 0.00 CNY and cross-checked with Qlib 0.9.7.', 'Table')
    add_docx_table(d, *tables['t3'], FULL_W_CM, [3.8, 2.2, 1.5, 1.7, 1.5, 1.5, 1.4, 1.9, 1.5], left=(0,), highlight_rows=(0, 1, 4))

    switch_cols(2)
    d.add_paragraph('4   Prespecified Investment Performance & Drawdown', style='Heading 1')
    d.add_paragraph(
        'LightGBM rank attains the strongest daily RankIC (0.0722) and finishes at CNY 99,674.69 (−0.33% net, +8.49 pp above H00300) with 9.61% MDD, '
        'outperforming price-return sorting (−4.89%) by +4.56 pp. The 50:50 blend preserves CNY 99,959.36 (−0.04%, +8.78 pp excess) with the lowest 8.77% MDD. '
        'Momentum earns +8.59% via top-10 winner concentration but suffers an 18.66% drawdown.'
    )
    d.add_paragraph('4.1   Order-Level Drawdown Replay', style='Heading 2')
    pic('fig5_drawdown_replay.png', COL_W_CM, 'Peak-to-trough waterfall attribution')
    cap(5, 'Cent-exact waterfall attribution of the primary LightGBM peak-to-trough drawdown (−CNY 9,783.24).')
    d.add_paragraph(
        'From 27 October 2025 (CNY 101,813.84) to 30 June 2026 (CNY 92,030.60), 195 filled orders across 32 execution dates incurred CNY 1,989.41 in frictions, '
        'with 600036.SH contributing −CNY 1,247.33 net and 14 January 2026 marking the worst execution day (−CNY 763.86).'
    )
    d.add_paragraph('5   Historical Ablations & Execution Robustness', style='Heading 1')
    cap(4, 'MASTER 2×2 module ablation daily RankIC (5-seed ensembles).', '', 'Table')
    add_docx_table(d, *tables['t4'], COL_W_CM, [2.6, 0.9, 0.9, 1.2, 1.2, 1.2], left=(0,), highlight_rows=(0,))
    cap(5, 'Historical net return (%) under 5d base / 2× cost / 10d interval.', '', 'Table')
    add_docx_table(d, *tables['t5'], COL_W_CM, [2.6, 1.95, 1.95, 1.95], left=(0,))
    d.add_paragraph(
        'Doubling commissions and slippage lowered annual returns by 2.04–4.81 pp across 27 historical accounts. Capping discretionary rank exits at two stocks '
        'lifted 2023 LightGBM net return from +7.71% to +26.44%, while MASTER matched replacements netted −0.119 pp across 137 rebalance dates.'
    )

    switch_cols(1)
    pic('fig6_historical_ablations.png', FULL_W_CM, 'Historical MASTER 2x2 ablation, cost/horizon stress, and turnover buffer')
    cap(6, 'Multi-year historical validation (2022–2024): MASTER 2×2 ablation, 2× cost & 10-day interval stress, and two-exit turnover buffer.')
    cap(6, 'Post-period exploratory hybrid strategies on the formal period and corrected 2022–2024 historical replays.', 'Non-blind post-period exploration; all ledgers reconciled to 0.00 CNY.', 'Table')
    add_docx_table(d, *tables['t6'], FULL_W_CM, [4.8, 2.2, 1.5, 1.7, 1.5, 1.5, 3.8], left=(0, 6), highlight_rows=(0, 1, 2))
    pic('fig7_exploratory_hybrids.png', FULL_W_CM, 'Exploratory hybrid wealth paths, risk-return frontier, and 2022-2024 replay')
    cap(7, 'Post-period exploratory hybrid wealth trajectories, risk–return frontier (46%–55% drawdown reduction), and 2022–2024 historical replays.')

    switch_cols(2)
    d.add_paragraph('6   Post-Period Exploratory Hybrid Strategies', style='Heading 1')
    d.add_paragraph(
        'Combining 75% 20-day momentum with 25% repaired LightGBM rank reaches CNY 109,836.05 (+9.84% net, +18.65 pp excess, 10.00% MDD); '
        'blending 25% 12-epoch MASTER rank reaches CNY 108,710.29 (+8.71% net, 8.39% MDD); and blending 25% low volatility reaches CNY 108,467.44 '
        '(+8.47% net, 8.47% MDD, or 7.21% MDD under bear half-risk). Three-year replays show strong 2023–2024 generalization (+12.35% and +28.62% for '
        'Momentum+LowVol) while qualifying 2022 bear-market sensitivity (−23.18% for LGB+Momentum without half-risk).'
    )
    d.add_paragraph('7   Conclusions and Limitations', style='Heading 1')
    d.add_paragraph(
        'Open-to-open return ranking markedly outperforms five-day price regression for portfolio construction. Blind V1 rankers halve benchmark drawdowns, '
        'while 75:25 momentum–ML/low-volatility hybrids offer an attractive risk–return frontier requiring prospective post-2026 validation. Daily open fills '
        'cannot guarantee limit-order queue priority, and raw vendor quotes remain private per data licenses.'
    )
    d.add_paragraph('References', style='Heading 2')
    for ref in [
        '[1] G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 30, 2017.',
        '[2] T. Li et al. MASTER: Market-Guided Stock Transformer for Stock Price Forecasting. AAAI 38(1), 2024.',
        '[3] X. Yang et al. Qlib: An AI-Oriented Quantitative Investment Platform. arXiv:2009.11189, 2020.',
        '[4] TongdaXin Daily Archive (Nov 2026), Ricequant Nov 2026 Bundle, CSI Notices, and ChinaAMC ETF 510330 Baskets.',
        '[5] S. Gu, B. Kelly, and D. Xiu. Empirical Asset Pricing via Machine Learning. Review of Financial Studies 33(5), 2020.',
        '[6] M. Leippold, Q. Wang, and W. Zhou. Machine Learning in the Chinese Stock Market. Journal of Financial Economics 145(2), 2022.',
        '[7] R. Novy-Marx and M. Velikov. A Taxonomy of Anomalies and Their Trading Costs. Review of Financial Studies 29(1), 2016.',
        '[8] A. Moreira and T. Muir. Volatility-Managed Portfolios. Journal of Finance 72(4), 2017.',
    ]:
        d.add_paragraph(ref, style='Reference')

    output.parent.mkdir(parents=True, exist_ok=True)
    d.save(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('assets', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--author', required=True)
    p.add_argument('--author-class', required=True)
    p.add_argument('--student-id', required=True)
    p.add_argument('--repo-url', required=True)
    p.add_argument('--site-url', required=True)
    p.add_argument('--html-out', type=Path, default=None)
    p.add_argument('--public-html-out', type=Path, default=None)
    args = p.parse_args()

    tables = load_paper_tables()
    build_editable_docx(
        args.assets,
        args.output,
        args.author,
        args.author_class,
        args.student_id,
        args.repo_url,
        args.site_url,
        tables,
    )
    if args.html_out is not None:
        build_camera_html(
            args.assets,
            args.html_out,
            args.author,
            args.author_class,
            args.student_id,
            args.repo_url,
            args.site_url,
            tables,
            public_mode=False,
        )
    if args.public_html_out is not None:
        build_camera_html(
            args.assets,
            args.public_html_out,
            'Yifei Lu',
            '',
            '',
            args.repo_url,
            args.site_url,
            tables,
            public_mode=True,
        )
    print('Built editable DOCX:', args.output)
    if args.html_out:
        print('Built camera-ready HTML:', args.html_out)
    if args.public_html_out:
        print('Built public anonymized HTML:', args.public_html_out)


if __name__ == '__main__':
    main()
