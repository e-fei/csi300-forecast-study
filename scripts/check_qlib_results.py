"""Independent Qlib analytics on the frozen V1 signals and daily NAVs, recorded locally."""
import argparse
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from account_common import ROOT, recorded, sha

FINAL = 'master-cutoff-20261129-a'
FIRST = 'formal-ledger-20261129-a'


def archived(run, receipt, name):
    path = ROOT/'private_runs'/run/name
    if sha(path) != receipt['private_files'][name]:
        raise ValueError('Archived input changed: '+name)
    return pd.read_csv(path, float_precision='round_trip')


def export_labels(path):
    # The project interpreter reads its own data adapters. Qlib runs in a separate interpreter.
    from audit_master_seeds import outcomes
    from run_formal_ledgers import prepare
    receipt = json.loads((ROOT/'evidence'/FINAL/'result.json').read_bytes())
    issued = archived(FINAL, receipt, 'issued.csv.gz')
    market, _, _, warnings, _, _ = prepare()
    answers = outcomes(issued[['date','symbol','target_date_in_period']], market, warnings)
    answers[['date','symbol','gross']].to_csv(path, index=False, float_format='%.17g')


def verify(run_id, project_python):
    os.environ['MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING'] = 'false'
    import qlib
    from qlib.contrib.eva.alpha import calc_ic
    from qlib.contrib.evaluate import risk_analysis
    from qlib.workflow import R
    if importlib.metadata.version('pyqlib') != '0.9.7':
        raise ValueError('Use pyqlib 0.9.7 for the locked risk formula')
    with recorded(run_id, ['scripts/check_qlib_results.py','scripts/audit_master_seeds.py','scripts/run_formal_ledgers.py',
                           'scripts/build_lightgbm_labels.py'], 'Qlib Recorder, signal RankIC and compounded NAV risk') as (out,local,meta,log):
        final_path = ROOT/'evidence'/FINAL/'result.json'
        first_path = ROOT/'evidence'/FIRST/'manifest.json'
        fm, bm = (json.loads(p.read_bytes()) for p in (final_path,first_path))
        accounts = archived(FINAL,fm,'five-accounts.csv').set_index('model')
        ranks = archived(FINAL,fm,'rank-scores.csv').set_index('model')
        issued = archived(FINAL,fm,'issued.csv.gz')
        days = pd.concat([archived(FIRST,bm,'days.csv.gz'), archived(FINAL,fm,'days.csv.gz')])
        models = sorted(accounts.index)
        assert models == sorted(ranks.index) == sorted(days.model.unique()) and len(models)==5
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/'labels.csv.gz'
            subprocess.run([project_python,__file__,'--export-labels',target],check=True,cwd=ROOT)
            answers = pd.read_csv(target,float_precision='round_trip')
        cols = ['date','symbol']
        pd.testing.assert_frame_equal(issued[cols],answers[cols])
        panel = issued[cols+[m+'_score' for m in models]].merge(answers,on=cols,validate='one_to_one')
        panel = panel.dropna(subset=['gross']).rename(columns={'date':'datetime','symbol':'instrument'}).set_index(['datetime','instrument'])
        assert panel.groupby(level='datetime').size().min() >= 10
        storage = (local/'mlruns').as_uri()
        qlib.init(provider_uri=str(local),exp_manager={'class':'MLflowExpManager','module_path':'qlib.workflow.expm',
                                                       'kwargs':{'uri':storage,'default_exp_name':'Task2'}})
        output = []
        with R.start(experiment_name='Task2-V1-audit',recorder_name=run_id,uri=storage):
            rec = R.get_recorder()
            rec.log_params(risk_mode='product', interval='daily', benchmark='H00300', source=FINAL)
            for model in models:
                obs = days[days.model.eq(model)].set_index('date').sort_index()
                nav = obs.nav_cent
                assert len(nav)==252 and nav.index.is_unique and nav.iloc[0]==10000000
                daily = nav.pct_change(fill_method=None).fillna(0.0)
                risk = risk_analysis(daily,N=252,freq=None,mode='product')
                dd = -100*risk.loc['max_drawdown','risk']
                ret = 100*((1+daily).prod()-1)
                excess = ret-100*(obs.h00300.iloc[-1]/obs.h00300.iloc[0]-1)
                _, ic = calc_ic(panel[model+'_score'],panel.gross,dropna=True)
                ref, rank = accounts.loc[model], ranks.loc[model]
                assert len(ic)==rank.days and len(panel)==rank.scored
                np.testing.assert_allclose([ret,dd,excess,ic.mean()],
                                           [ref.return_pct,ref.max_dd_pct,ref.excess_pp,rank.mean_daily_rank_ic],rtol=0,atol=1e-9)
                rec.log_metrics(**{model+'_drawdown_pct':dd, model+'_mean_rank_ic':float(ic.mean())})
                output.append(dict(model=model, closes=len(nav), scored_stock_days=len(panel), ranked_dates=len(ic),
                                   compounded_return_pct=ret, qlib_max_dd_pct=dd, ledger_max_dd_pct=ref.max_dd_pct,
                                   excess_pp=excess, qlib_mean_rank_ic=ic.mean(), reference_rank_ic=rank.mean_daily_rank_ic))
            frame = pd.DataFrame(output)
            rec.save_objects(**{'comparison.pkl':frame})
            pd.testing.assert_frame_equal(rec.load_object('comparison.pkl'),frame)
            meta['recorder_id'] = rec.id
        frame.to_csv(out/'comparison.csv',index=False,float_format='%.15g')
        meta.update(years=[2025,2026],formal_period=[days.date.min(),days.date.max()],qlib=qlib.__version__,
                    mlflow=importlib.metadata.version('mlflow'),result_sha256=sha(final_path),ledger_sha256=sha(first_path),
                    qlib_risk_source=sha(Path(inspect.getfile(risk_analysis))),qlib_ic_source=sha(Path(inspect.getfile(calc_ic))),
                    recorder_path='mlruns',model_fits=0,
                    command=f'<qlib-python> scripts/check_qlib_results.py --run-id {run_id} --project-python .venv/bin/python')
        locked = subprocess.check_output([sys.executable,'-m','pip','--disable-pip-version-check','list','--format=freeze'],text=True)
        (local/'evaluation-environment.txt').write_text(locked)
        log('Five original accounts passed the Qlib signal and compounded drawdown comparison.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--export-labels',type=Path)
    mode.add_argument('--run-id')
    parser.add_argument('--project-python',type=Path,default=ROOT/'.venv/bin/python')
    args = parser.parse_args()
    if args.export_labels:
        export_labels(args.export_labels)
    else:
        verify(args.run_id,args.project_python.absolute())
