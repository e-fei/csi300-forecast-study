"""Temporary loopback viewer for two authorized GPUs. No terminal, raw logs, or uploads."""
import argparse
import csv
import html
import io
import json
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


RUN = 'master-matrix-20261129-a'
FINAL = 'master-cutoff-20261129-a'
FOLDER = Path(__file__).resolve().parents[1] / 'evidence'
FIELDS = 'index,name,utilization.gpu,memory.used,memory.total,temperature.gpu'
SAMPLE = re.compile(r'^EPOCH (\S+) ((?:202[234]|cutoff)-(?:full|no_market|no_peers|neither)-s[0-4]-(?:price|ranking)) ([1-8]) of ([1-8])$')
BEIJING = timezone(timedelta(hours=8))


def parse(raw):
    stamp, card0, card1, log0, log1 = raw.strip().splitlines()
    when = datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
    rows = []
    for i, (line, log) in enumerate(zip((card0, card1), (log0, log1))):
        card, name, util, mem, total, temp = next(csv.reader(io.StringIO(line), skipinitialspace=True))
        idx, util, mem, total, temp = map(int, (card, util, mem, total, temp))
        match = SAMPLE.fullmatch(log)
        if idx != i or name != 'NVIDIA A800-SXM4-80GB' or not 0 <= util <= 100 or not 0 <= mem <= total or total != 81920 or not 0 < temp < 115:
            raise ValueError('unexpected nvidia-smi output')
        if not match or not match[2].endswith(('-price', '-ranking')[i]):
            raise ValueError('no matching project epoch in this lane')
        last = datetime.fromisoformat(match[1])
        rows.append(dict(index=idx, name=name, utilization=util, memory_mib=mem, capacity_mib=total,
                         temperature_c=temp, epoch_utc=last.isoformat(), job=match[2],
                         epoch=int(match[3]), limit=int(match[4]), epoch_age_s=(when-last).total_seconds()))
    return dict(sample_utc=stamp, beijing=when.astimezone(BEIJING).strftime('%Y-%m-%d %H:%M:%S'), cards=rows)


def read_sample(host, phase):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9.-]*', host):
        raise ValueError('invalid configured host')
    files = ('continuation-price.log', 'continuation-ranking.log') if phase == 'history' else tuple(f'private_runs/{FINAL}/final-{i}.log' for i in range(2))
    # Only two driver rows and the last epoch of each of our two logs leave the server.
    cmd = f'set -eu\ncd "$HOME/master-coursework/{RUN}"\ndate -u +%FT%TZ\nnvidia-smi -i 0,1 --query-gpu={FIELDS} --format=csv,noheader,nounits\n'
    cmd += '\n'.join(f"grep '^EPOCH ' {p} | tail -n 1" for p in files)
    args = ['ssh', '-o', 'BatchMode=yes', '-o', 'PreferredAuthentications=publickey', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=7', host, cmd]
    return parse(subprocess.check_output(args, text=True, timeout=15, stderr=subprocess.DEVNULL))


def page(sample, rid):
    def esc(x): return html.escape(str(x))
    table = ''.join(f"<tr><td>{r['index']}</td><td>{esc(r['name'])}</td><td>{r['utilization']}%</td><td>{r['memory_mib']:,} / {r['capacity_mib']:,} MiB</td><td>{r['temperature_c']} °C</td></tr>" for r in sample['cards'])
    logs = ''.join(f"<p><b>GPU {r['index']}</b>　{esc(r['job'])}　轮次 {r['epoch']} / {r['limit']}<br><small>{esc(r['epoch_utc'])} · 采样前 {r['epoch_age_s']:.0f} 秒</small></p>" for r in sample['cards'])
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MASTER · A800 现场监控</title>
<style>body{{margin:0;color:#172a36;font:16px system-ui,sans-serif}}main{{max-width:56rem;margin:auto;padding:2rem 1.5rem}}header{{border-top:5px solid #16745e}}h1{{font-size:1.7rem}}h2{{font-size:1.1rem;margin-top:2rem}}small,footer{{color:#465968}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;border-bottom:1px solid #c6d3d3;padding:.7rem .2rem}}footer{{border-top:1px solid #c6d3d3;margin-top:1.5rem;padding-top:.7rem;font-size:.85rem}}</style>
<main><header><h1>MASTER 训练 · 两张 A800 现场监控</h1><p>采样时间（北京） <strong>{esc(sample['beijing'])}</strong></p></header><h2>显卡读数</h2><table><tr><th>卡号</th><th>设备</th><th>利用率</th><th>已用 / 总显存</th><th>温度</th></tr>{table}</table>
<h2>本项目最近完成的训练轮次</h2>{logs}<footer>来源：nvidia-smi 单次整卡读数、项目训练日志　|　{esc(rid)}<br>价格任务在 0 号卡，排名任务在 1 号卡。时间为同一次请求所取，读数不是全程平均值。</footer></main></html>'''


def serve(host, phase, port):
    rid = RUN if phase == 'history' else FINAL
    state = {}

    class View(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != '/devices' or self.headers.get('Host') not in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}:
                self.send_error(404); return
            try:
                if 'sample' not in state or time.monotonic()-state['checked'] > 4:
                    sample = read_sample(host, phase)
                    state.update(sample=sample, checked=time.monotonic())
                    stamp = datetime.strptime(sample['beijing'], '%Y-%m-%d %H:%M:%S').strftime('%Y%m%d-%H%M%S')
                    out = FOLDER / rid / f'gpu-browser-{stamp}.json'
                    data = json.dumps(dict(run_id=rid, **sample), indent=2)+'\n'
                    if not out.exists():
                        with out.open('x') as f: f.write(data)
                    elif out.read_text() != data:
                        raise ValueError('sample collision')
                body = page(state['sample'], rid).encode()
            except (ValueError, OSError, subprocess.SubprocessError):
                self.send_error(503, 'No verified sample available'); return
            self.send_response(200); self.send_header('Content-type', 'text/html; charset=utf-8'); self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    with HTTPServer(('127.0.0.1', port), View) as server:
        print(f'Local hardware monitor: http://127.0.0.1:{server.server_port}/devices', flush=True)
        server.timeout = 2; end = time.monotonic()+300
        while time.monotonic() < end: server.handle_request()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('host'); p.add_argument('--phase',choices=['history','final'],default='history'); p.add_argument('--port',type=int,default=0)
    a=p.parse_args(); serve(a.host,a.phase,a.port)
