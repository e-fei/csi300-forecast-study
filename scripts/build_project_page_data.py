"""Export aggregate portfolio-level daily NAV trajectories (no raw stock quotes) as JSON/JS for the interactive project page."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence'
PR = ROOT / 'private_runs'
FINAL = 'master-cutoff-20261129-a'


def export_js(dest_js: Path):
    f_days = pd.concat([
        pd.read_csv(PR / 'formal-ledger-20261129-a' / 'days.csv.gz'),
        pd.read_csv(PR / FINAL / 'days.csv.gz'),
    ])
    e_days = pd.read_csv(PR / 'master-explore-20261206-e' / 'days.csv.gz')

    base_df = f_days[f_days.model.eq('repaired')].sort_values('date')
    dates = base_df['date'].tolist()
    h0 = float(base_df['h00300'].iloc[0])
    bench_nav = [round(float(v) / h0 * 100000.0, 2) for v in base_df['h00300']]

    def get_nav(df, model_key):
        g = df[df.model.eq(model_key)].sort_values('date')
        assert g['date'].tolist() == dates
        return [round(float(v) / 100.0, 2) for v in g['nav_cent']]

    payload = {
        'dates': dates,
        'benchmark': {
            'id': 'csi300_tr',
            'name': 'CSI 300 Total Return',
            'color': '#64748B',
            'dash': '5,4',
            'returnPct': -8.82,
            'excessPp': 0.00,
            'mddPct': 19.23,
            'endYuan': 91182.59,
            'nav': bench_nav,
        },
        'frozen': [
            {
                'id': 'repaired',
                'name': 'LightGBM Rank (Primary)',
                'color': '#1B365D',
                'returnPct': -0.33,
                'excessPp': 8.49,
                'mddPct': 9.61,
                'rankIC': '0.0722',
                'endYuan': 99674.69,
                'nav': get_nav(f_days, 'repaired'),
            },
            {
                'id': 'fusion',
                'name': '50:50 LGB–MASTER Blend',
                'color': '#16695B',
                'returnPct': -0.04,
                'excessPp': 8.78,
                'mddPct': 8.77,
                'rankIC': '0.0692',
                'endYuan': 99959.36,
                'nav': get_nav(f_days, 'fusion'),
            },
            {
                'id': 'master',
                'name': 'MASTER Rank (5-Seed)',
                'color': '#B83A2D',
                'returnPct': -3.47,
                'excessPp': 5.35,
                'mddPct': 9.27,
                'rankIC': '0.0537',
                'endYuan': 96531.26,
                'nav': get_nav(f_days, 'master'),
            },
            {
                'id': 'price_head',
                'name': 'LightGBM Price-Return',
                'color': '#6B4C7A',
                'returnPct': -4.89,
                'excessPp': 3.93,
                'mddPct': 14.39,
                'rankIC': '0.0072',
                'endYuan': 95109.66,
                'nav': get_nav(f_days, 'price_head'),
            },
            {
                'id': 'momentum20',
                'name': '20-Day Momentum Rule',
                'color': '#C57B18',
                'returnPct': 8.59,
                'excessPp': 17.40,
                'mddPct': 18.66,
                'rankIC': '−0.0083',
                'endYuan': 108586.41,
                'nav': get_nav(f_days, 'momentum20'),
            },
        ],
        'exploratory': [
            {
                'id': 'lgb_mom75',
                'name': '★ 25% LightGBM + 75% Momentum',
                'color': '#1B365D',
                'star': True,
                'returnPct': 9.84,
                'excessPp': 18.65,
                'mddPct': 10.00,
                'endYuan': 109836.05,
                'replay': '−23.2% / −0.7% / +17.9%',
                'nav': get_nav(e_days, 'lgb_mom75'),
            },
            {
                'id': 'master12_mom75',
                'name': '★ 25% Extended MASTER + 75% Momentum',
                'color': '#B83A2D',
                'star': True,
                'returnPct': 8.71,
                'excessPp': 17.53,
                'mddPct': 8.39,
                'endYuan': 108710.29,
                'replay': 'Formal-cutoff fit',
                'nav': get_nav(e_days, 'master12_mom75'),
            },
            {
                'id': 'mom75_lowvol25',
                'name': '★ 75% Momentum + 25% Low Volatility',
                'color': '#16695B',
                'star': True,
                'returnPct': 8.47,
                'excessPp': 17.28,
                'mddPct': 8.47,
                'endYuan': 108467.44,
                'replay': '−14.4% / +12.3% / +28.6%',
                'nav': get_nav(e_days, 'mom75_lowvol25'),
            },
            {
                'id': 'mom75_lowvol25_bearhalf',
                'name': '75% Mom + 25% LowVol (Bear Half-Risk)',
                'color': '#6B4C7A',
                'star': False,
                'returnPct': 5.90,
                'excessPp': 14.72,
                'mddPct': 7.21,
                'endYuan': 105900.01,
                'replay': '−8.6% / +8.3% / +10.7%',
                'nav': get_nav(e_days, 'mom75_lowvol25_bearhalf'),
            },
            {
                'id': 'exp_momentum20',
                'name': 'Pure 20-Day Momentum (Reference)',
                'color': '#C57B18',
                'star': False,
                'returnPct': 8.59,
                'excessPp': 17.40,
                'mddPct': 18.66,
                'endYuan': 108586.41,
                'replay': '−34.2% / −6.3% / −3.1%',
                'nav': get_nav(e_days, 'momentum20'),
            },
        ],
    }

    dest_js.parent.mkdir(parents=True, exist_ok=True)
    dest_js.write_text('window.STUDY_DATA = ' + json.dumps(payload, separators=(',', ':')) + ';\n', encoding='utf-8')
    print('Wrote', dest_js, f'({dest_js.stat().st_size} bytes)')


if __name__ == '__main__':
    import sys
    export_js(Path(sys.argv[1]))
