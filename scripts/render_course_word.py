"""Render via the bundled DOCX renderer with existing local CJK fonts in its ephemeral profile."""
import argparse
import importlib.util
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('document',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--renderer',type=Path,required=True); p.add_argument('--font',type=Path,action='append',required=True); a=p.parse_args()
    if a.output.exists(): p.error('new render directory required')
    if not all(f.is_file() for f in a.font): p.error('use an installed local CJK font; do not redistribute the font')
    spec=importlib.util.spec_from_file_location('course_docx_renderer',a.renderer); renderer=importlib.util.module_from_spec(spec); spec.loader.exec_module(renderer)
    base=renderer._build_lo_env
    def with_fonts(tmp):
        env=base(tmp); target=Path(tmp)/'user'/'fonts'; target.mkdir(parents=True,exist_ok=True)
        for f in a.font:
            link=target/f.name
            if not link.exists(): link.symlink_to(f.resolve())
        return env
    renderer._build_lo_env=with_fonts; a.output.mkdir(parents=True)
    renderer.rasterize(str(a.document.resolve()),str(a.output.resolve()),150,False,True)
    print('Rendered',len(list(a.output.glob('page-*.png'))),'page(s).')


if __name__=='__main__': main()
