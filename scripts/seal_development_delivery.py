"""Archive the model report's source versions, public redraws, test output and private deliverable hashes."""
import difflib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from fetch_tdx_intake import ROOT,sha
from plot_development import ablations,data_figure,diagnostics,performance,showcase
from run_tdx_intake import now,write_json


def main():
    train='model-20261128-a'; rid='report-20261128-a'; src=ROOT/'evidence'/train; out=src.with_name(rid)
    private=ROOT/'private_runs'/rid; check=src.with_name(train+'-check'); figs=src.with_name(train+'-figures')
    if (out/'manifest.json').exists(): raise ValueError('delivery already sealed')
    paths=['docs/development-model.md','README.md','docs/work-log.md','scripts/plot_development.py','scripts/verify_development.py',
           'scripts/selection_ties.py','scripts/rebalance_signals.py','scripts/write_development_report.py','scripts/render_course_word.py',
           'scripts/render_event_png.cjs','scripts/seal_development_delivery.py','tests/test_rebalance_signals.py','tests/test_selection_ties.py']
    parents=[src/'manifest.json',check/'verification.json',figs/'manifest.json',src.with_name('signals-20261128-a')/'manifest.json',src.with_name('ties-20261128-a')/'manifest.json']
    m={'run_id':rid,'start':now(),'command':'python scripts/seal_development_delivery.py','device':'CPU','purpose':'seal existing report, chart and test evidence only',
       'sources':{v:sha(ROOT/v) for v in paths},'parents':{p.parent.name:sha(p) for p in parents},'model_run_id':train}
    try:
        (private/'source.patch').write_text(''.join(l for v in paths for l in difflib.unified_diff([], (ROOT/v).read_text().splitlines(keepends=True),fromfile='/dev/null',tofile='b/'+v)))
        proc=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (out/'tests.log').write_text(proc.stdout); proc.check_returncode()
        with TemporaryDirectory() as tmp:
            redraw=Path(tmp); performance(src,redraw); ablations(src,redraw); data_figure(src,redraw); diagnostics(src,check,redraw)
            showcase(src,ROOT/'private_runs'/train,redraw)
            for f in redraw.iterdir():
                ref=ROOT/'private_runs'/figs.name/f.name if f.name=='showcase.svg' else figs/f.name
                if sha(f)!=sha(ref): raise ValueError('figure redraw mismatch: '+f.name)
            m['byte_identical_redraws']=sorted(f.name for f in redraw.iterdir())
        word=private/'预测与选股正文.docx'; rend=private/'checked'
        with ZipFile(word) as z: tree=ET.fromstring(z.read('word/document.xml'))
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        assert len(tree.findall('.//w:tbl',ns))==2 and len(tree.findall('.//w:drawing',ns))==2
        assert sorted(p.name for p in rend.glob('page-*.png'))==['page-1.png','page-2.png']
        m['report']={'word':word.name,'pages':2,'native_tables':2,'embedded_figures':2,'visual_review':'Both corrected rendered pages inspected; Chinese text, axes, captions and page numbers visible.',
          'first_render':'Initial renderer lacked a usable CJK font; the unapproved preview remains private under render/. Deliver only checked/ or the Word source.',
          'build':'python scripts/write_development_report.py private_runs/report-20261128-a/预测与选股正文.docx',
          'preview':'python scripts/render_course_word.py <docx> <new-dir> --renderer <bundled render_docx.py> --font <local CJK font>',
          'python_docx':'1.2.0','Pillow':'13.0.0'}
        m.update(status='success',exit=0)
    except Exception as e: m.update(status='failed',exit=1,error=repr(e)); raise
    finally:
        m['end']=now(); m['outputs']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}
        m['local_delivery_files']={str(f.relative_to(private)):sha(f) for f in sorted(private.rglob('*')) if f.is_file() and 'render' not in f.relative_to(private).parts}
        write_json(out/'manifest.json',m)
    print('Unit tests passed; five SVGs redrawn identically; two-page report and supplementary sources sealed.')


if __name__=='__main__': main()
