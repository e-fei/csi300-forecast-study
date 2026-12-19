"""Generate top-venue publication figures and original upstream model diagrams from frozen ledgers."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-task2-cache')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageChops
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence'
PR = ROOT / 'private_runs'
TP_FIG = ROOT / 'third_party' / 'figures'
FINAL = 'master-cutoff-20261129-a'

# Top-venue academic colorblind-safe ink palette
NAVY = '#1B365D'
RUST = '#B83A2D'
TEAL = '#16695B'
AMBER = '#C57B18'
PLUM = '#6B4C7A'
SLATE = '#475569'
GRAY = '#64748B'
LIGHT_GRAY = '#CBD5E1'


def set_publication_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8.1,
        'axes.titlesize': 8.7,
        'axes.titleweight': 'bold',
        'axes.labelsize': 8.1,
        'axes.unicode_minus': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.65,
        'axes.edgecolor': '#334155',
        'xtick.color': '#1E293B',
        'ytick.color': '#1E293B',
        'xtick.labelsize': 7.3,
        'ytick.labelsize': 7.3,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 2.8,
        'ytick.major.size': 2.8,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'text.color': '#0F172A',
        'legend.frameon': False,
        'legend.fontsize': 7.1,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def save_pub(fig, dest: Path, dpi: int = 600, also_svg: bool = True):
    fig.savefig(dest, dpi=dpi, bbox_inches='tight', pad_inches=0.04)
    if also_svg:
        fig.savefig(dest.with_suffix('.svg'), bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def checked_csv(run: str, file: str, manifest: str = 'manifest.json') -> pd.DataFrame:
    stamp = json.loads((EV / run / manifest).read_bytes())
    p = PR / run / file
    if hashlib.sha256(p.read_bytes()).hexdigest() != stamp['private_files'][file]:
        raise ValueError('input digest mismatch: ' + file)
    return pd.read_csv(p, float_precision='round_trip')


def trim_whitespace(im: Image.Image, pad: int = 10) -> Image.Image:
    bg = Image.new('RGB', im.size, (255, 255, 255))
    diff = ImageChops.difference(im.convert('RGB'), bg)
    bbox = diff.getbbox()
    if not bbox:
        return im
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(im.width, bbox[2] + pad)
    y1 = min(im.height, bbox[3] + pad)
    return im.convert('RGB').crop((x0, y0, x1, y1))


def fig1_lightgbm_original(dest: Path):
    """Compose official Microsoft LightGBM level-wise vs. leaf-wise author diagrams untouched."""
    lvl = trim_whitespace(Image.open(TP_FIG / 'lgb_level_wise.png'), pad=4)
    leaf = trim_whitespace(Image.open(TP_FIG / 'lgb_leaf_wise.png'), pad=4)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 2.16), gridspec_kw={'height_ratios': [1, 1.12]})
    fig.subplots_adjust(hspace=0.06, left=0.01, right=0.99, top=0.96, bottom=0.01)

    ax1.imshow(lvl)
    ax1.axis('off')
    ax1.text(-0.01, 1.01, '(a)', transform=ax1.transAxes, fontsize=8.8, weight='bold', va='bottom')

    ax2.imshow(leaf)
    ax2.axis('off')
    ax2.text(-0.01, 1.01, '(b)', transform=ax2.transAxes, fontsize=8.8, weight='bold', va='bottom')

    save_pub(fig, dest, dpi=600, also_svg=False)


def fig2_master_original(dest: Path):
    """Render verbatim vector Figure 2 from Li et al. (AAAI 2024, MASTER-framework.pdf) at 600 DPI."""
    doc = pdfium.PdfDocument(str(TP_FIG / 'MASTER-framework.pdf'))
    page = doc[0]
    bitmap = page.render(scale=600.0 / 72.0)
    pil_img = trim_whitespace(bitmap.to_pil(), pad=14)
    pil_img.save(dest, dpi=(600, 600))
    doc.close()


def format_date_axis(ax, series):
    dates = pd.to_datetime([series.iloc[0], '2026-01-15', '2026-04-15', '2026-07-15', series.iloc[-1]])
    ax.set_xticks(dates)
    ax.set_xticklabels([d.strftime('%Y-%m') for d in dates], fontsize=6.9)
    ax.margins(x=0.015)


def fig3_price_forecast(dest: Path, audit_csv: Path):
    """Three-panel five-session price prediction, paired bootstrap CI, and error tail quantiles."""
    issued = checked_csv(FINAL, 'issued.csv.gz', 'result.json')
    quotes = checked_csv('formal-open-20261129-b', 'quote-projection.csv.gz')
    good = quotes.loc[
        ~quotes.halt & quotes.tdx_close.gt(0) & quotes.tdx_close.eq(quotes.rq_close),
        ['date', 'symbol', 'rq_close'],
    ]
    scored = issued.loc[issued.target_date_in_period.notna()].merge(
        good.rename(columns={'date': 'target_date_in_period'}),
        on=['target_date_in_period', 'symbol'],
        validate='one_to_one',
    )
    assert len(scored) == 60635
    scored['actual'] = scored.rq_close / 100.0

    orig = checked_csv(FINAL, 'five-day-price.csv', 'result.json')
    orig_all = orig.query("subset=='all'").set_index('model')
    orig_ex = orig.query("subset=='ex_action'").set_index('model')

    actual = scored.actual
    rows = []
    for model in ('unchanged', 'ridge', 'lightgbm', 'master', 'fusion'):
        err = (scored[model + '_yuan'] - actual).abs()
        assert abs(err.mean() - orig_all.loc[model, 'mae_yuan']) < 1e-12
        diff = (scored['unchanged_yuan'] - actual).abs() - err
        groups = diff.groupby(scored.date, sort=True).agg(['sum', 'count'])
        n = len(groups)
        starts = np.random.default_rng(20261129).integers(n, size=(2000, int(np.ceil(n / 10))))
        idx = ((starts[:, :, None] + np.arange(10)) % n).reshape(2000, -1)[:, :n]
        intervals = groups['sum'].to_numpy()[idx].sum(axis=1) / groups['count'].to_numpy()[idx].sum(axis=1)
        lo, hi = np.quantile(intervals, [0.025, 0.975])
        rows.append(
            dict(model=model, stock_days=len(scored), signal_dates=n, mae=err.mean(), improvement=diff.mean(), low=lo, high=hi)
        )
    stat = pd.DataFrame(rows)
    stat.to_csv(audit_csv, index=False, float_format='%.12g')

    fig = plt.figure(figsize=(8.65, 2.24))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.34, 1.15, 1.16], height_ratios=[2.25, 1.0], hspace=0.14, wspace=0.34)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[1, 0], sharex=ax_p)
    ax_ci = fig.add_subplot(gs[:, 1])
    ax_q = fig.add_subplot(gs[:, 2])

    # Panel (a): 600036.SH trajectory + residual sub-panel
    path = scored.loc[scored.symbol.eq('sh600036')].sort_values('target_date_in_period')
    x = pd.to_datetime(path.target_date_in_period)
    ax_p.plot(x, path.actual, color='#64748B', lw=1.15, label='Realized close')
    ax_p.plot(x, path.lightgbm_yuan, color=RUST, lw=0.82, ls='--', alpha=0.95, label='LightGBM forecast')
    ax_p.set_title('(a) China Merchants Bank (600036)', loc='left', pad=5)
    ax_p.set_ylabel('Close (CNY)')
    ax_p.legend(loc='lower left', frameon=False, handlelength=1.4, fontsize=6.7, borderpad=0.1)
    ax_p.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    plt.setp(ax_p.get_xticklabels(), visible=False)

    resid = path.lightgbm_yuan - path.actual
    ax_r.axhline(0, color='#64748B', lw=0.55, ls='--')
    ax_r.fill_between(x, 0, resid, where=(resid >= 0), color=NAVY, alpha=0.25, interpolate=True)
    ax_r.fill_between(x, 0, resid, where=(resid < 0), color=RUST, alpha=0.25, interpolate=True)
    ax_r.plot(x, resid, color=NAVY, lw=0.58)
    ax_r.set_ylabel('Error', fontsize=7.3)
    ax_r.set_ylim(-4.2, 4.2)
    ax_r.set_yticks([-3, 0, 3])
    ax_r.grid(axis='y', color=LIGHT_GRAY, lw=0.4, ls=':')
    format_date_axis(ax_r, x)

    # Panel (b): Paired MAE gain with 95% circular block bootstrap CI
    ax_ci.set_title('(b) Paired MAE gain vs. no change', loc='left', pad=5)
    ax_ci.axvspan(-1.5, 1.5, color='#F1F5F9', zorder=0)
    ax_ci.axvline(0, lw=0.75, ls='--', color='#64748B', zorder=1)
    order = [('fusion', '50:50 blend', TEAL), ('lightgbm', 'LightGBM', NAVY), ('master', 'MASTER', RUST), ('ridge', 'Ridge', PLUM)]
    st_idx = stat.set_index('model')
    for j, (key, lbl, col) in enumerate(order):
        r = st_idx.loc[key]
        ax_ci.errorbar(
            r.improvement * 1000,
            j,
            xerr=[[(r.improvement - r.low) * 1000], [(r.high - r.improvement) * 1000]],
            fmt='o',
            ms=4.2,
            color=col,
            ecolor=col,
            elinewidth=1.15,
            capsize=2.6,
            capthick=0.9,
            zorder=3,
        )
        ax_ci.text(
            r.improvement * 1000,
            j - 0.24,
            f"{r.improvement*1000:+.2f} [{r.low*1000:+.1f}, {r.high*1000:+.1f}]",
            ha='center',
            va='bottom',
            fontsize=6.3,
            color='#1E293B',
            zorder=4,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.5),
        )
    ax_ci.set_yticks(range(len(order)))
    ax_ci.set_yticklabels([o[1] for o in order])
    ax_ci.set_ylim(3.55, -0.82)
    ax_ci.set_xlim(-14.6, 15.0)
    ax_ci.set_xlabel(r'MAE reduction ($\times 10^{-3}$ CNY / share)')
    ax_ci.grid(axis='x', color=LIGHT_GRAY, lw=0.45, ls='--')

    # Panel (c): Error distribution profile
    ax_q.set_title('(c) Error profile across regimes', loc='left', pad=5)
    m_keys = ['unchanged', 'ridge', 'master', 'lightgbm', 'fusion']
    m_lbls = ['No chg.', 'Ridge', 'MASTER', 'LGB', '50:50']
    x_pos = np.arange(len(m_keys))
    med = [orig_all.loc[k, 'median_abs_error_yuan'] for k in m_keys]
    mae_all = [orig_all.loc[k, 'mae_yuan'] for k in m_keys]
    mae_act = [orig_ex.loc[k, 'mae_yuan'] for k in m_keys]
    p90 = [orig_all.loc[k, 'p90_abs_error_yuan'] for k in m_keys]

    ax_q.vlines(x_pos, med, p90, color='#94A3B8', lw=1.2, zorder=1, label='50th–90th pct.')
    ax_q.scatter(x_pos, p90, marker='_', s=34, color=SLATE, lw=1.3, zorder=3)
    ax_q.scatter(x_pos, med, marker='s', s=16, color=TEAL, zorder=3, label='Median |e|')
    ax_q.scatter(x_pos, mae_all, marker='o', s=22, color=NAVY, zorder=4, label='All MAE')
    ax_q.scatter(x_pos, mae_act, marker='^', s=22, color=RUST, zorder=4, label='Ex-date MAE')
    ax_q.set_xticks(x_pos)
    ax_q.set_xticklabels(m_lbls, fontsize=7.0)
    ax_q.set_xlim(-0.58, 4.58)
    ax_q.set_ylabel('Absolute error (CNY)')
    ax_q.set_ylim(0, 5.15)
    ax_q.set_yticks([0, 1, 2, 3, 4])
    ax_q.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax_q.legend(
        loc='upper center',
        ncol=2,
        fontsize=6.4,
        handlelength=1.15,
        handletextpad=0.3,
        columnspacing=0.85,
        labelspacing=0.25,
        frameon=True,
        facecolor='white',
        edgecolor='#E2E8F0',
        framealpha=0.96,
    )

    save_pub(fig, dest)


def fig4_frozen_accounts(dest: Path):
    """Prespecified V1 blind accounts: NAV, underwater drawdown, exposure & frictions."""
    days = pd.concat([
        checked_csv('formal-ledger-20261129-a', 'days.csv.gz'),
        checked_csv(FINAL, 'days.csv.gz', 'result.json'),
    ])
    acc = checked_csv(FINAL, 'five-accounts.csv', 'result.json').set_index('model')

    fig = plt.figure(figsize=(8.65, 3.45))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.56, 1.04], wspace=0.24)
    gs_left = outer[0].subgridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.26)
    gs_right = outer[1].subgridspec(2, 1, height_ratios=[1.08, 1.0], hspace=0.56)
    ax_nav = fig.add_subplot(gs_left[0])
    ax_dd = fig.add_subplot(gs_left[1], sharex=ax_nav)
    ax_exp = fig.add_subplot(gs_right[0])
    ax_cost = fig.add_subplot(gs_right[1])

    specs = [
        ('momentum20', 'Momentum (+8.59%)', AMBER, '-', 1.28),
        ('fusion', '50:50 blend (−0.04%)', TEAL, '-', 1.22),
        ('repaired', 'LGB rank (−0.33%)', NAVY, '-', 1.48),
        ('master', 'MASTER (−3.47%)', RUST, '--', 1.05),
        ('price_head', 'LGB price (−4.89%)', PLUM, ':', 1.02),
        ('benchmark', 'CSI 300 TR (−8.82%)', '#64748B', '-.', 1.05),
    ]

    peak_dt = pd.to_datetime('2025-10-27')
    trough_dt = pd.to_datetime('2026-06-30')
    ax_nav.axvspan(peak_dt, trough_dt, color='#FEF2F2', alpha=0.85, zorder=0)
    ax_dd.axvspan(peak_dt, trough_dt, color='#FEF2F2', alpha=0.85, zorder=0)

    for key, label, col, ls, lw in specs:
        g = days.loc[days.model.eq('repaired' if key == 'benchmark' else key)].sort_values('date')
        x = pd.to_datetime(g.date)
        nav = (g.h00300 / g.h00300.iloc[0] * 100.0) if key == 'benchmark' else (g.nav_cent / 1e5)
        dd = 100.0 * (nav / nav.cummax() - 1.0)
        ax_nav.plot(x, nav, color=col, ls=ls, lw=lw, label=label)
        ax_dd.plot(x, dd, color=col, ls=ls, lw=lw)

    ax_nav.axhline(100.0, color='#64748B', lw=0.55, ls='--')
    ax_nav.set_title('(a) Cumulative net asset value (prespecified V1 protocol)', loc='left', pad=22)
    ax_nav.set_ylabel("Net assets (CNY '000)")
    ax_nav.set_ylim(86, 136)
    ax_nav.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax_nav.legend(
        bbox_to_anchor=(0.0, 1.015),
        loc='lower left',
        ncol=3,
        fontsize=6.2,
        borderaxespad=0.0,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.75,
    )
    ax_nav.text(pd.to_datetime('2026-02-26'), 87.6, 'Shaded: LGB rank MDD window', fontsize=6.3, color=RUST, ha='center')
    plt.setp(ax_nav.get_xticklabels(), visible=False)

    ax_dd.axhline(-19.23, color='#64748B', lw=0.5, ls=':', alpha=0.8)
    ax_dd.set_title('(b) Running peak-to-trough drawdown', loc='left', pad=4)
    ax_dd.set_ylabel('Drawdown (%)')
    ax_dd.set_ylim(-21.5, 1.0)
    ax_dd.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    format_date_axis(ax_dd, x)

    # Panel (c): Dynamic equity exposure of primary LightGBM vs Momentum
    g_lgb = days.loc[days.model.eq('repaired')].sort_values('date')
    g_mom = days.loc[days.model.eq('momentum20')].sort_values('date')
    x_e = pd.to_datetime(g_lgb.date)
    ax_exp.fill_between(x_e, 0, g_lgb.exposure_pct, color=NAVY, alpha=0.13)
    ax_exp.plot(x_e, g_lgb.exposure_pct.rolling(5, min_periods=1).mean(), color=NAVY, lw=1.05, label='LGB rank (62.9% avg)')
    ax_exp.plot(x_e, g_mom.exposure_pct.rolling(5, min_periods=1).mean(), color=AMBER, lw=0.95, ls='--', label='Momentum (57.9% avg)')
    ax_exp.set_title('(c) Realized equity exposure (5-day MA)', loc='left', pad=18)
    ax_exp.set_ylabel('Stock weight (%)')
    ax_exp.set_ylim(0, 102)
    ax_exp.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax_exp.legend(bbox_to_anchor=(0.0, 1.01), loc='lower left', ncol=2, fontsize=6.25, borderaxespad=0.0, handlelength=1.2, columnspacing=0.7)
    format_date_axis(ax_exp, x_e)

    # Panel (d): Stacked transaction friction decomposition across the 5 frozen accounts
    cost_models = ['repaired', 'fusion', 'master', 'price_head', 'momentum20']
    cost_labels = ['LGB rank', '50:50 blend', 'MASTER', 'LGB price', 'Momentum']
    y_c = np.arange(len(cost_models))
    comm = np.array([acc.loc[m, 'commission_yuan'] for m in cost_models])
    slip = np.array([acc.loc[m, 'slippage_yuan'] for m in cost_models])
    stamp = np.array([acc.loc[m, 'stamp_yuan'] for m in cost_models])
    other = np.array([acc.loc[m, 'dividend_tax_yuan'] + acc.loc[m, 'transfer_yuan'] for m in cost_models])

    ax_cost.barh(y_c, comm, height=0.54, color=NAVY, alpha=0.88, label='Comm.')
    ax_cost.barh(y_c, slip, left=comm, height=0.54, color=TEAL, alpha=0.88, label='Slippage')
    ax_cost.barh(y_c, stamp, left=comm + slip, height=0.54, color=AMBER, alpha=0.88, label='Stamp')
    ax_cost.barh(y_c, other, left=comm + slip + stamp, height=0.54, color=RUST, alpha=0.85, label='Div./xfer')

    totals = comm + slip + stamp + other
    for yi, tot in enumerate(totals):
        ax_cost.text(tot + 55, yi, f"{tot:,.0f}", va='center', ha='left', fontsize=6.45, color='#1E293B')

    ax_cost.set_yticks(y_c)
    ax_cost.set_yticklabels(cost_labels, fontsize=7.0)
    ax_cost.invert_yaxis()
    ax_cost.set_xlim(0, 4050)
    ax_cost.set_xlabel('Cumulative frictions & taxes (CNY)')
    ax_cost.set_title('(d) Realized cost attribution', loc='left', pad=16)
    ax_cost.grid(axis='x', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax_cost.legend(
        bbox_to_anchor=(0.0, 1.015, 1.0, 0.1),
        loc='lower left',
        mode='expand',
        ncol=4,
        fontsize=5.95,
        borderaxespad=0.0,
        handlelength=0.85,
        handletextpad=0.3,
        columnspacing=0.4,
    )

    save_pub(fig, dest)


def fig5_drawdown_replay(dest: Path):
    """Single-column waterfall attribution of primary LightGBM peak-to-trough drawdown (net per stock, matching text)."""
    attr = pd.read_csv(PR / 'drawdown-replay-20261209-a' / 'peak-to-trough-attribution.csv')
    total_pnl_yuan = attr['pnl_cent'].sum() / 100.0
    total_fees_yuan = attr['fees_cent'].sum() / 100.0
    assert abs(total_pnl_yuan - (-9783.24)) < 1e-6
    assert abs(total_fees_yuan - 1989.41) < 1e-6

    attr['net_yuan'] = attr['pnl_cent'] / 100.0
    attr_sorted = attr.sort_values('net_yuan')

    worst4 = attr_sorted.head(4)
    best3 = attr_sorted.tail(3).iloc[::-1]
    mid_net = attr_sorted.iloc[4:-3]['net_yuan'].sum()

    items = []
    for _, r in worst4.iterrows():
        items.append((r['symbol'].upper().replace('SH', '').replace('SZ', '') + ' (net)', r['net_yuan'], RUST))
    items.append(('Other 43 holdings', mid_net, '#8C564B'))
    for _, r in best3.iterrows():
        items.append((r['symbol'].upper().replace('SH', '').replace('SZ', '') + ' (net)', r['net_yuan'], TEAL))

    assert abs(sum(v for _, v, _ in items) - (-9783.24)) < 1e-6

    fig, ax = plt.subplots(figsize=(3.48, 2.52))
    y_pos = np.arange(len(items))
    vals = [v for _, v, _ in items]
    cols = [c for _, _, c in items]
    lbls = [l for l, _, _ in items]

    running = 0.0
    for i, (val, col) in enumerate(zip(vals, cols)):
        start = running
        ax.barh(i, val, left=start, height=0.58, color=col, alpha=0.88, edgecolor=col, lw=0.4, zorder=3)
        running += val
        if i + 1 < len(vals):
            ax.plot([running, running], [i + 0.29, i + 0.71], color='#94A3B8', lw=0.55, ls=':', zorder=2)
        if val < 0:
            ax.text(running - 180, i, f"{val:+,.0f}", va='center', ha='right', fontsize=6.3, color='#0F172A', zorder=5)
        elif i < len(vals) - 1:
            # Place positive-bar labels left of start so they never cross the -9,783 dashed net line
            ax.text(start - 180, i, f"{val:+,.0f}", va='center', ha='right', fontsize=6.3, color='#0F172A', zorder=5)
        else:
            # Final bar terminates at -9,783.24; place its label cleanly to the right of the dashed line
            ax.text(running + 220, i, f"{val:+,.0f}", va='center', ha='left', fontsize=6.3, color='#0F172A', zorder=5)

    ax.axvline(0, color='#475569', lw=0.65, ls='--', zorder=1)
    ax.axvline(-9783.24, color=NAVY, lw=0.85, ls='-.', zorder=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbls, fontsize=6.75)
    ax.invert_yaxis()
    ax.set_xlim(-15400, 1200)
    ax.set_xlabel('Cumulative peak-to-trough net P&L (CNY)')
    ax.set_title('Peak-to-trough attribution (−CNY 9,783.24, −9.61%)', loc='left', fontsize=7.95, pad=5)
    ax.grid(axis='x', color=LIGHT_GRAY, lw=0.45, ls='--')

    # Place summary callout cleanly in open lower-right whitespace
    ax.text(
        -6800,
        6.05,
        'Peak: 101,813.84 (2025-10-27)\n'
        'Trough: 92,030.60 (2026-06-30)\n'
        'Incl. 195-order fees: −1,989.41\n'
        'Worst day: 2026-01-14 (−763.86)\n'
        'Ledger diff: 0.00 CNY',
        fontsize=6.15,
        va='center',
        ha='left',
        color='#1E293B',
        bbox=dict(boxstyle='round,pad=0.34', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.55),
    )

    save_pub(fig, dest)


def fig6_historical_ablations(dest: Path):
    """Three-panel historical validation (2022-2024): MASTER 2x2 ablations, cost/horizon stress, turnover cap."""
    hist = pd.read_csv(EV / 'master-matrix-20261129-a' / 'history-scores.csv')
    ens = hist[hist.seed.eq('ensemble')].set_index(['variant', 'year'])
    rank_ci = pd.read_csv(EV / 'master-matrix-20261129-a' / 'full-ensemble-audit.csv').set_index('year')

    sens = pd.read_csv(EV / 'history-sensitivity-20261209-a' / 'comparison.csv').set_index(['model', 'year', 'scenario'])
    a3 = pd.read_csv(EV / 'portfolio-a3-20261129-b' / 'comparison.csv').set_index(['year', 'model', 'budget', 'exit_rule'])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.05, 2.35), gridspec_kw={'width_ratios': [1.08, 1.15, 1.02]})
    fig.subplots_adjust(wspace=0.35)

    # Panel (a): MASTER 2x2 ablation RankIC across 2022-2024
    years = [2022, 2023, 2024]
    x = np.arange(len(years))
    variants = [
        ('full', 'Full MASTER', NAVY),
        ('no_market', 'w/o Market gate', RUST),
        ('no_peers', 'w/o Peer attn.', AMBER),
        ('neither', 'Both removed', GRAY),
    ]
    w = 0.19
    for i, (vkey, vlbl, col) in enumerate(variants):
        vals = [ens.loc[(vkey, y), 'mean_daily_rank_ic'] for y in years]
        pos = x + (i - 1.5) * w
        ax1.bar(pos, vals, width=w * 0.9, color=col, alpha=0.88, label=vlbl)
        if vkey == 'full':
            lows = [vals[k] - rank_ci.loc[y, 'rank_ic_95_low'] for k, y in enumerate(years)]
            highs = [rank_ci.loc[y, 'rank_ic_95_high'] - vals[k] for k, y in enumerate(years)]
            ax1.errorbar(pos, vals, yerr=[lows, highs], fmt='none', ecolor='#0F172A', elinewidth=0.85, capsize=2.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(y) for y in years])
    ax1.set_ylabel('Mean daily RankIC')
    ax1.set_ylim(0, 0.148)
    ax1.set_title('(a) MASTER 2×2 module ablation', loc='left', pad=5)
    ax1.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax1.legend(loc='upper left', fontsize=6.3, handlelength=1.0, labelspacing=0.22)

    # Panel (b): Execution cost & horizon sensitivity
    ax2.set_title('(b) Cost (2×) & 10-day interval stress', loc='left', pad=5)
    ax2.axhline(0, color='#64748B', lw=0.55, ls='--')
    scenarios = [
        ('base', '5-day base', NAVY, 'o'),
        ('double_cost', '5-day, 2× cost', RUST, 's'),
        ('ten_sessions', '10-day base', TEAL, '^'),
    ]
    for sc_key, sc_lbl, col, mk in scenarios:
        lgb_v = [sens.loc[('repaired_labels', y, sc_key), 'return_pct'] for y in years]
        mst_v = [sens.loc[('master', y, sc_key), 'return_pct'] for y in years]
        ax2.plot(x - 0.07, lgb_v, color=col, marker=mk, ms=3.8, lw=1.1, label=f'LGB: {sc_lbl}')
        ax2.plot(x + 0.07, mst_v, color=col, marker=mk, ms=3.4, lw=0.85, ls=':', alpha=0.82)
    ax2.set_xticks(x)
    ax2.set_xticklabels(['2022', '2023', '2024'])
    ax2.set_xlim(-0.32, 2.32)
    ax2.set_ylabel('Annual net return (%)')
    ax2.set_ylim(-26, 44)
    ax2.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax2.legend(loc='upper left', fontsize=6.0, handlelength=1.25, labelspacing=0.18, frameon=True, facecolor='white', edgecolor='none', framealpha=0.88)
    ax2.text(
        2.22,
        -22.2,
        'Solid: LightGBM\nDotted: MASTER',
        fontsize=5.9,
        color='#334155',
        ha='right',
        va='bottom',
        bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#CBD5E1', lw=0.45, alpha=0.92),
    )

    # Panel (c): Turnover exit cap (cap-2 vs uncapped) on LightGBM dynamic budget
    ax3.set_title('(c) Rank-exit buffer (LightGBM)', loc='left', pad=5)
    ax3.axhline(0, color='#64748B', lw=0.55, ls='--')
    cap2_ret = [a3.loc[(y, 'repaired_labels', 'dynamic', 'cap2'), 'return_pct'] for y in years]
    uncap_ret = [a3.loc[(y, 'repaired_labels', 'dynamic', 'uncapped'), 'return_pct'] for y in years]
    cap2_to = [a3.loc[(y, 'repaired_labels', 'dynamic', 'cap2'), 'turnover_oneway_pct'] for y in years]
    uncap_to = [a3.loc[(y, 'repaired_labels', 'dynamic', 'uncapped'), 'turnover_oneway_pct'] for y in years]

    bw = 0.32
    ax3.bar(x - bw / 2, cap2_ret, width=bw, color=NAVY, alpha=0.9, label='Cap ≤2 exits (V1)')
    ax3.bar(x + bw / 2, uncap_ret, width=bw, color='#94A3B8', alpha=0.9, label='Uncapped exits')
    ax3.text(
        0.84,
        cap2_ret[1] + 2.0,
        f'+18.7 pp\n(TO {cap2_to[1]:.0f}% vs {uncap_to[1]:.0f}%)',
        fontsize=5.25,
        color=NAVY,
        ha='center',
        va='bottom',
        weight='bold',
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels(['2022', '2023', '2024'])
    ax3.set_ylabel('Annual net return (%)')
    ax3.set_ylim(-18, 46)
    ax3.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax3.legend(loc='upper left', fontsize=6.05, handlelength=1.0, frameon=True, facecolor='white', edgecolor='none', framealpha=0.88)

    save_pub(fig, dest)


def fig7_exploratory_hybrids(dest: Path):
    """Flagship 3-panel showcase of post-period exploratory hybrids (+9.84%, +8.71%, +8.47%) and 3-year replay."""
    exp_cmp = pd.read_csv(EV / 'master-explore-20261206-e' / 'comparison.csv').set_index('model')
    exp_days = pd.read_csv(PR / 'master-explore-20261206-e' / 'days.csv.gz')
    frozen_acc = checked_csv(FINAL, 'five-accounts.csv', 'result.json').set_index('model')
    frozen_days = checked_csv('formal-ledger-20261129-a', 'days.csv.gz')
    hist_fix = pd.read_csv(EV / 'blend-history-fix-20261209-a' / 'comparison.csv').set_index(['year', 'model'])

    fig, (ax_nav, ax_front, ax_hist) = plt.subplots(
        1, 3, figsize=(8.95, 2.46), gridspec_kw={'width_ratios': [1.28, 1.22, 1.04]}
    )
    fig.subplots_adjust(wspace=0.29)

    # Panel (a): Daily NAV trajectories of the 3 Star Hybrids vs Pure Momentum, Frozen LGB, and CSI 300 TR
    nav_specs = [
        ('lgb_mom75', '25% LGB + 75% Mom (+9.84%)', NAVY, '-', 1.52),
        ('master12_mom75', '25% MASTER + 75% Mom (+8.71%)', RUST, '-', 1.32),
        ('mom75_lowvol25', '75% Mom + 25% LowVol (+8.47%)', TEAL, '-', 1.25),
        ('momentum20', 'Pure 20d Momentum (+8.59%)', AMBER, '--', 1.05),
    ]
    for mkey, lbl, col, ls, lw in nav_specs:
        g = exp_days[exp_days.model.eq(mkey)].sort_values('date')
        dts = pd.to_datetime(g.date)
        ax_nav.plot(dts, g.nav_cent / 1e5, color=col, ls=ls, lw=lw, label=lbl)

    g_flgb = frozen_days[frozen_days.model.eq('repaired')].sort_values('date')
    dts_f = pd.to_datetime(g_flgb.date)
    ax_nav.plot(dts_f, g_flgb.nav_cent / 1e5, color=GRAY, ls=':', lw=0.95, label='Frozen LGB rank (−0.33%)')
    ax_nav.plot(dts_f, g_flgb.h00300 / g_flgb.h00300.iloc[0] * 100.0, color='#64748B', ls='-.', lw=1.0, label='CSI 300 TR (−8.82%)')

    ax_nav.axhline(100.0, color='#64748B', lw=0.5, ls='--')
    ax_nav.set_title('(a) Exploratory hybrid wealth paths', loc='left', pad=5)
    ax_nav.set_ylabel("Net assets (CNY '000)")
    ax_nav.set_ylim(87, 152)
    ax_nav.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax_nav.legend(loc='upper left', fontsize=5.7, handlelength=1.25, labelspacing=0.16, frameon=True, facecolor='white', edgecolor='none', framealpha=0.92)
    format_date_axis(ax_nav, dts)

    # Panel (b): Risk-Return Efficiency Frontier (Max Drawdown % vs Net Return %)
    ax_front.set_title('(b) Return vs. drawdown', loc='left', pad=5)
    ax_front.axvspan(6.6, 10.6, ymin=0.58, ymax=0.92, color='#ECFDF5', alpha=0.88, zorder=0)
    ax_front.axhline(0, color='#64748B', lw=0.55, ls='--', zorder=1)

    star_keys = {'lgb_mom75', 'master12_mom75', 'mom75_lowvol25', 'mom75_lowvol25_bearhalf', 'momentum20'}
    for mkey, r in exp_cmp.iterrows():
        if mkey not in star_keys:
            ax_front.scatter(r.max_dd_pct, r.return_pct, color='#94A3B8', marker='o', s=17, alpha=0.8, zorder=2)

    for fkey in ('repaired', 'fusion', 'master'):
        fr = frozen_acc.loc[fkey]
        ax_front.scatter(fr.max_dd_pct, fr.return_pct, color=GRAY, marker='^', s=20, alpha=0.85, zorder=2)
    ax_front.text(10.2, -2.6, 'Frozen V1\nML accounts', fontsize=5.7, color=GRAY)

    b0 = frozen_acc.iloc[0]
    ax_front.scatter(b0.benchmark_max_dd_pct, b0.benchmark_pct, color=SLATE, marker='X', s=30, zorder=3)
    ax_front.text(18.7, -8.2, 'CSI 300 TR\n(−8.82%)', fontsize=5.7, color=SLATE, ha='right')

    # Star points with clean radial leader lines, dark readable ink, and zero overlap
    star_annotations = [
        ('lgb_mom75', '25% LGB+Mom (+9.84%)', NAVY, NAVY, '*', 74, (11.1, 12.1), 'left', True),
        ('master12_mom75', '25% MASTER+Mom (+8.71%)', RUST, RUST, '*', 70, (6.15, 13.8), 'left', True),
        ('mom75_lowvol25', '75% Mom+LowVol\n(+8.47%)', TEAL, TEAL, '*', 70, (10.8, 5.8), 'left', True),
        ('mom75_lowvol25_bearhalf', 'Half-risk (+5.90%, 7.21% DD)', PLUM, PLUM, 'D', 25, (6.2, 2.0), 'left', True),
        ('momentum20', 'Pure Mom\n(+8.59%, 18.66% DD)', AMBER, '#9A5B0C', 'o', 32, (20.4, 3.7), 'right', True),
    ]
    for mkey, lbl, col, tcol, mk, sz, (tx, ty), ha, use_arrow in star_annotations:
        r = exp_cmp.loc[mkey]
        ax_front.scatter(r.max_dd_pct, r.return_pct, color=col, marker=mk, s=sz, zorder=5, edgecolors='white', lw=0.45)
        if use_arrow:
            ax_front.annotate(
                lbl,
                xy=(r.max_dd_pct, r.return_pct),
                xytext=(tx, ty),
                fontsize=5.55,
                color=tcol,
                weight='bold' if mk == '*' else 'normal',
                ha=ha,
                va='center',
                arrowprops=dict(arrowstyle='-', color=tcol, lw=0.55, alpha=0.85, shrinkA=1, shrinkB=3),
            )

    ax_front.annotate(
        '',
        xy=(10.45, 8.65),
        xytext=(18.10, 8.59),
        arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.85, ls='--'),
    )
    ax_front.text(14.3, 9.35, '−46% to −55% MDD', fontsize=5.65, color=TEAL, ha='center', weight='bold')

    ax_front.set_xlim(5.8, 20.7)
    ax_front.set_ylim(-11.0, 15.3)
    ax_front.set_xlabel('Maximum drawdown (%) [lower ←]')
    ax_front.set_ylabel('Net cumulative return (%)')
    ax_front.grid(True, color=LIGHT_GRAY, lw=0.4, ls='--')

    # Panel (c): 3-Year Historical Out-of-Sample Replay (2022, 2023, 2024)
    ax_hist.set_title('(c) Historical replay (2022–2024)', loc='left', pad=5)
    ax_hist.axhline(0, color='#64748B', lw=0.55, ls='--')
    yrs = [2022, 2023, 2024]
    xh = np.arange(len(yrs))
    h_series = [
        ('mom75_lowvol25', '75% Mom + 25% LowVol', TEAL),
        ('lgb_mom75', '25% LGB + 75% Mom', NAVY),
        ('lgb_mom75_bearhalf', '25% LGB + Mom (def.)', PLUM),
        ('momentum20', 'Pure 20d Momentum', AMBER),
    ]
    bw = 0.20
    for i, (mkey, mlbl, col) in enumerate(h_series):
        vals = [hist_fix.loc[(y, mkey), 'return_pct'] for y in yrs]
        ax_hist.bar(xh + (i - 1.5) * bw, vals, width=bw * 0.92, color=col, alpha=0.88, label=mlbl)

    ax_hist.set_xticks(xh)
    ax_hist.set_xticklabels(['2022', '2023', '2024'])
    ax_hist.set_ylabel('Annual net return (%)')
    ax_hist.set_ylim(-38, 52)
    ax_hist.grid(axis='y', color=LIGHT_GRAY, lw=0.45, ls='--')
    ax_hist.legend(loc='upper left', fontsize=5.65, handlelength=0.95, labelspacing=0.18, frameon=True, facecolor='white', edgecolor='none', framealpha=0.92)

    save_pub(fig, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('assets', type=Path)
    p.add_argument('audit', type=Path)
    args = p.parse_args()

    set_publication_style()
    args.assets.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)

    fig1_lightgbm_original(args.assets / 'fig1_lgb_original.png')
    fig2_master_original(args.assets / 'fig2_master_original.png')
    fig3_price_forecast(args.assets / 'fig3_price_forecast.png', args.audit)
    fig4_frozen_accounts(args.assets / 'fig4_frozen_accounts.png')
    fig5_drawdown_replay(args.assets / 'fig5_drawdown_replay.png')
    fig6_historical_ablations(args.assets / 'fig6_historical_ablations.png')
    fig7_exploratory_hybrids(args.assets / 'fig7_exploratory_hybrids.png')
    print('Generated all 7 publication figures in', args.assets)


if __name__ == '__main__':
    main()
