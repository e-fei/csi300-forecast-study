"""Rebuild a D11/D12 report figure directly from the saved aggregate tables."""
import csv
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


def plot(out):
    def rows(name):
        with (out / name).open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))

    coverage = rows('coverage.csv')
    metrics = rows('baseline_by_year.csv')
    windows = list(dict.fromkeys(r['window'] for r in coverage))
    symbols = list(dict.fromkeys(r['symbol'] for r in coverage))
    grid = {(r['symbol'], r['window']): r for r in coverage}
    svg = ET.Element('svg', {'xmlns':'http://www.w3.org/2000/svg','viewBox':'0 0 1080 560','width':'1080','height':'560','role':'img'})
    ET.SubElement(svg, 'title').text = '十只 A 股日线覆盖与历史不变价基线'
    def box(x,y,w,h,color):
        ET.SubElement(svg,'rect',dict(x=str(x),y=str(y),width=str(w),height=str(h),fill=color))
    def text(x,y,msg,size=14,weight=400,color='#172d36',center=False):
        a={'x':str(x),'y':str(y),'fill':color,'font-size':str(size),'font-weight':str(weight),'font-family':'PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif'}
        if center:
            a['text-anchor']='middle'
        ET.SubElement(svg,'text',a).text=str(msg)
    box(0,0,1080,560,'#ffffff')
    text(32,46,'十只 A 股：日线覆盖与五日价格基线',29,700)
    text(32,74,'通达信未复权日线  ·  对照独立开市日历  ·  正式投资期只核覆盖',15,400,'#425963')
    text(32,116,'01  可用报价 / 开市日（天）',18,700)
    titles={'2022':'2022','2023':'2023','2024':'2024','investment':'正式期'}
    for j,w in enumerate(windows): text(169+108*j,144,titles[w],14,600,center=True)
    for i,symbol in enumerate(symbols):
        y=156+i*25
        text(33,y+15,symbol.upper(),13,600 if i==len(symbols)-1 else 400)
        for j,w in enumerate(windows):
            r=grid[symbol,w]; good=int(r['usable'])==int(r['sessions']) and int(r['off_calendar'])==0
            box(122+108*j,y,94,21,'#d5ede5' if good else '#ffe2a8')
            text(169+108*j,y+15,r['usable']+' / '+r['sessions'],13,500,center=True)
    text(32,455,'绿：完整　黄：有缺口或日历外记录。末行为价格指数。',13,400,'#425963')
    text(614,116,'02  “五天后等于今天”的平均误差',18,700)
    text(614,143,'每条柱的单位：占预测当天收盘价的百分比',13,400,'#425963')
    vmax=max([float(r['mean_abs_pct_of_signal']) for r in metrics if r['mean_abs_pct_of_signal']]+[1.0])
    for i,r in enumerate(metrics):
        y=173+i*77; v=float(r['mean_abs_pct_of_signal']) if r['mean_abs_pct_of_signal'] else None
        text(614,y+12,r['year'],16,600)
        box(682,y,234,13,'#e9eef0')
        if v is not None: box(682,y,234*v/vmax,13,'#276d78')
        text(928,y+13,f'{v:.2f}%' if v is not None else '无样本',15,600)
        mae=r['mae_yuan']; text(682,y+36,(f'平均差 {float(mae):.2f} 元' if mae else '无样本')+f'   ·   {r["scored"]} 条',13,400,'#425963')
    text(614,427,'价格基线只用 2022—2024 年，样本固定为上述 10 股。',13,400,'#425963')
    text(614,450,'这是价格误差，不是收益率；不涉及买卖或费用。',13,400,'#425963')
    box(32,480,1016,1,'#cdd8d9')
    text(32,507,'正式期：2025-10-10 至 2026-10-23；停牌或无法核验的报价不前填。',13,400,'#425963')
    text(32,533,f'D11 / D12   ·   {out.name}   ·   同目录 CSV 原表可重画',12,400,'#546a71')
    ET.ElementTree(svg).write(out/'intake.svg',encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
