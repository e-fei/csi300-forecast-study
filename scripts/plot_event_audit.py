"""Regenerate the course report figure using only shareable, derived result tables."""
import argparse
import csv
from decimal import Decimal
from html import escape
from pathlib import Path


def draw(directory):
    def rows(name):
        with (directory/name).open(newline='') as f:
            return list(csv.DictReader(f))
    batches = rows('membership_batches.csv'); cases = {r['case']: r for r in rows('case_summary.csv')}
    b = rows('benchmark_coverage.csv')[0]; checks = rows('reconciliation.csv')
    total = sum(int(r['stages']) for r in checks); gap = max(int(r['max_diff_cent']) for r in checks)
    color, gray, green, amber = '#17313e', '#445c64', '#11715f', '#965114'
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="645" viewBox="0 0 1160 645" role="img" aria-labelledby="t d">',
             '<title id="t">选股名单、账户事件与比较基准的核验</title>',
             '<desc id="d">两批指数换样与基金清单核对，分红及停牌账户逐分复算，基准只统计覆盖天数。</desc>',
             '<rect width="1160" height="645" fill="white"/>',
             '<g font-family="PingFang SC, Noto Sans CJK SC, Arial Unicode MS, sans-serif">']
    def text(x, y, value, size=18, fill=color, bold=False):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{650 if bold else 400}">{escape(str(value))}</text>')
    def line(x1, y1, x2, y2, hue='#ccd8d9', width=1):
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{hue}" stroke-width="{width}"/>')
    text(44, 46, '数据与交易核验', 31, bold=True)
    text(45, 78, '正式投资期查名单和基准；历史案例查现金、持股和费用。', 18, gray)
    line(44, 100, 1116, 100, color, 2); line(580, 124, 580, 513)
    text(44, 145, '01  指数换样：核对整批进出', 22, green, True)
    text(44, 178, '中证公告  ×  华夏沪深 300 ETF 当日清单', 17, gray)
    for i, r in enumerate(batches):
        y = 223 + i * 115
        text(44, y, f"{r['old_date']} 收盘后  →  {r['new_date']} 开盘", 19, bold=True)
        for j, (label, key, expected) in enumerate([('调出', 'out_agree', 'official_out'), ('调入', 'in_agree', 'official_in')]):
            x = 45 + j*245
            text(x, y+35, label, 17, gray); text(x+52, y+35, f"{r[key]} / {r[expected]} 项一致", 18, green)
            line(x, y+52, x+175, y+52, '#d8e6e3', 5)
            line(x, y+52, x+175*int(r[key])/int(r[expected]), y+52, green, 5)
    text(44, 446, '比较基准：沪深 300 全收益指数（H00300）', 18, bold=True)
    text(44, 478, f"{b['first']} 至 {b['last']}：{b['matched']} / {b['expected']} 个交易日", 18, gray)
    text(611, 145, '02  交易账本：核对钱和股票', 22, green, True)
    text(611, 179, '独立案例账户各以 100,000 元开始。', 17, gray)
    div, halt = cases['dividend'], cases['halt']; amount = f"{Decimal(div['dividend_yuan']):.2f}"
    text(611, 223, '招商银行  ·  2024-07-10 至 07-11', 20, bold=True)
    text(611, 259, f"登记 {div['bought']} 股，确认应收 {amount} 元。", 18)
    text(611, 290, f"发放时现金增加 {amount} 元，应收回到 0。", 18, green)
    text(611, 350, '国泰君安  ·  2024-09-05 至 10-10', 20, bold=True)
    text(611, 386, f"停牌时申请卖 {halt['sell_requested']} 股，成交 {halt['sell_filled']} 股。", 18, amber)
    text(611, 417, f"停牌 {halt['halt_sessions']} 个交易日继续保留 {halt['bought']} 股。", 18)
    text(611, 478, f'复算：{total} 个账本时点，金额最大差异 {gap} 分。', 18, green, True)
    line(44, 513, 1116, 513)
    text(44, 551, f"案例费用：两笔买入分别为 {div['fees_yuan']} 元、{halt['fees_yuan']} 元；拒单费用为 0。", 17, gray)
    text(44, 581, '现金分红按到账时的税前金额记账。这里只展示核对结果，不展示正式投资收益。', 16, gray)
    text(44, 615, '证据 D13–D15   /   '+directory.name, 15, gray)
    parts.extend(['</g>', '</svg>']); (directory/'event-audit.svg').write_text('\n'.join(parts)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('directory', type=Path); draw(p.parse_args().directory)
