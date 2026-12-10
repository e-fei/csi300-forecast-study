"""Build a local, editable two-page course-report extract from fixed machine results."""
import argparse
import csv
import io
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

from fetch_tdx_intake import ROOT


def records(path):
    with path.open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))


def font(style,size=None,color=None):
    style.font.name='Arial'; style._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Hiragino Sans GB')
    if size: style.font.size=Pt(size)
    if color: style.font.color.rgb=RGBColor.from_string(color)


def table(doc,columns,rows,widths):
    t=doc.add_table(rows=1,cols=len(columns)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    for c,w in zip(t.columns,widths): c.width=Cm(w)
    for i,values in enumerate([columns,*rows]):
        cells=t.rows[0].cells if i==0 else t.add_row().cells
        for j,(c,value) in enumerate(zip(cells,values)):
            c.width=Cm(widths[j]); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            props=c._tc.get_or_add_tcPr(); sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'E2ECEA' if i==0 else 'F4F7F7' if i%2==0 else 'FFFFFF'); props.append(sh)
            p=c.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER; pf=p.paragraph_format; pf.space_before=Pt(3); pf.space_after=Pt(3); pf.line_spacing=1.08
            r=p.add_run(str(value)); font(r,9.2,'163B42'); r.bold=i==0
    return t


def graphic(doc,path,rel_crop,width,alt):
    with Image.open(path) as im:
        crop=im.crop((0,round(im.height*rel_crop[0]),im.width,round(im.height*rel_crop[1]))); buf=io.BytesIO(); crop.save(buf,format='PNG'); buf.seek(0)
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(0); p.paragraph_format.line_spacing=1
    shape=p.add_run().add_picture(buf,width=Cm(width)); shape._inline.docPr.set('descr',alt)


def cap(d,txt):
    p=d.add_paragraph(); p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(6)
    r=p.add_run(txt); font(r,9,'395A63')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('output',type=Path); a=ap.parse_args()
    if a.output.exists(): ap.error('new output path required')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run='model-20261128-a'; pub=ROOT/'evidence'/run; raw=ROOT/'private_runs'/run; figs=pub.with_name(run+'-figures')
    by=lambda file:{(r['year'],r['model']):r for r in records(pub/file)}
    p=by('price-by-year.csv'); rank=by('rank-by-year.csv'); years=sorted(set(y for y,_ in p)); bank=next(r for r in records(raw/'showcase.csv') if r['price_status']=='scored')
    ties=records(ROOT/'evidence/ties-20261128-a/by-year.csv'); t={(r['year'],r['model']):r for r in ties}
    msum=lambda name:sum(int(t[(y,name)]['boundary_days']) for y in years)
    d=Document(); sec=d.sections[0]; sec.page_width=Cm(21); sec.page_height=Cm(29.7); sec.left_margin=Cm(2.2); sec.right_margin=Cm(2.2)
    sec.top_margin=Cm(1.85); sec.bottom_margin=Cm(1.9); sec.header_distance=Cm(.8); sec.footer_distance=Cm(.8)
    st=d.styles['Normal']; font(st,11,'172D34'); st.paragraph_format.line_spacing=1.32; st.paragraph_format.space_after=Pt(5)
    for typ,n,shade in [('Title',23,'000000'),('Heading 1',20,'102E36'),('Heading 2',14,'174E52')]:
        s=d.styles[typ]; font(s,n,shade); s.font.bold=True; s.font.italic=False; s.paragraph_format.space_before=Pt(8 if typ=='Heading 2' else 0); s.paragraph_format.space_after=Pt(6)
        pr=s._element.get_or_add_pPr(); border=pr.find(qn('w:pBdr'))
        if border is not None: pr.remove(border)
    hp=sec.header.paragraphs[0]; font(hp.add_run('机器学习实训    /    Task 2                                      历史验证   2022 至 2024 年'),9,'49636A')
    fp=sec.footer.paragraphs[0]; fp.alignment=WD_ALIGN_PARAGRAPH.RIGHT; font(fp.add_run('实验 '+run+'     ·     '),8,'50666C'); field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); fp._p.append(field)
    d.core_properties.title='沪深主板股票的五日价格预测与选股'; d.core_properties.author='课程项目组'; d.core_properties.comments=''
    d.add_paragraph('沪深主板股票的五日价格预测与选股','Title')
    d.add_paragraph('我们让模型每天收盘后做两件事：报出一只股票五个交易日后的收盘价，再给当天候选股票排出名次。逐年检验后，完整 LightGBM 在 2024 年的价格误差略低于“价格不变”，但前两年误差更高。要判断它能否选股，还须单看排名。')
    d.add_heading('数据与训练',level=2)
    d.add_paragraph('我们按上个月最后一份完整的沪深 300 名单选取沪深主板股票。2018 至 2024 年的 84 个月涉及 455 只不同股票。以通达信日线计算 20 个指标：6 个看走势、6 个看波动及日内位置、4 个看成交活跃度、4 个看大盘环境。连续 21 个交易日报价完整才发信号，共得到 448,624 条可用记录。')
    d.add_paragraph('每次用 2018 年起且在考试年前已知道答案的资料训练，分别考 2022、2023、2024 年。岭回归尝试用一组权重组合指标，LightGBM 则用 80 轮决策树学习指标的条件组合。价格模型学习五日涨跌，再用当天收盘价换算成人民币。')
    d.add_heading('五日收盘价预测',level=2)
    table(d,['验证年','可评分样本','价格不变','岭回归','LightGBM'],[[y,f"{int(p[y,'lightgbm']['scored']):,}",*[f"{float(p[y,k]['mae_yuan']):.3f}" for k in ('unchanged','ridge','lightgbm')]] for y in years],[2.2,3.4,3.6,3.4,3.7])
    cap(d,'表 1  每只股票的预测价与真实价相差多少元，再求平均。同一年三种方法使用完全相同的可评分样本。')
    d.add_paragraph(f"例如，{bank['date']} 招商银行收盘 {float(bank['close']):.2f} 元。完整模型给 {bank['price_date']} 报出 {float(bank['lightgbm__price_yuan']):.2f} 元，实际收盘 {float(bank['future_close']):.2f} 元。这次模型低估约 {float(bank['future_close'])-float(bank['lightgbm__price_yuan']):.2f} 元；直接沿用当日价格只差 {abs(float(bank['future_close'])-float(bank['close'])):.2f} 元。该股票和取首个样本的规则在拟合前已定。")
    graphic(d,raw.with_name(run+'-figures')/'showcase.png',(151/724,430/724),16.55,'招商银行 2024 年实际收盘价和提前五个交易日的两种预测')
    cap(d,'图 1  招商银行全年五日预测。横轴是目标日，不是发预测的日子；同一竖线上可以直接比较预测与实价。')
    d.add_page_break(); d.add_heading('选股结果与因子消融',level=1)
    d.add_paragraph('排名模型单独学习从下一交易日开盘到第六个交易日开盘的报价变化。先给当日所有合格股票打分，再用后来的表现核对名次。每天求一次预测名次与实际名次的相关系数，再取年度平均；越大越好，零附近表示区分强弱的能力很弱。')
    table(d,['验证年','20 日动量','岭回归','完整树','去掉大盘指标'],[[y,*[f"{float(rank[y,k]['mean_rank_ic']):+.4f}" for k in ('momentum20','ridge','lightgbm','without_market')]] for y in years],[2.2,3.2,3.2,3.5,4.2])
    cap(d,'表 2  每日排名相关的年度均值。每年发出 242 天名单，其中 236 天可用当年后续行情核对名次。')
    d.add_heading('四组指标各做了什么',level=2)
    d.add_paragraph('每次只拿掉一组指标，用原样本和参数重新学习。拿掉个股走势后三年的排名都变差；拿掉大盘环境后三年都改善，其中 2022 和 2023 年转为正数。成交活跃度的作用随年份变化。')
    graphic(d,figs/'ablations.png',(156/625,546/625),16.55,'四次配对消融对三个年份价格和排名的影响')
    cap(d,'图 2  减法方向均为“移除后减完整模型”。左边误差下降为好；右边排名相关上升为好。')
    d.add_heading('从模型排名到交易名单',level=2)
    d.add_paragraph(f'实际选前十时，完整树有 {msum("lightgbm")} 个交易日的第十名与第十一名完全同分，而去掉大盘指标后仅 {msum("without_market")} 天。遇到同分我们事先约定按代码排序。这说明完整模型约一半的交易日不能独立决定最后一个名额。我们已从每日预测取出历史账户的 147 个调仓日，每份名单标出最早可尝试买卖的下一开盘日。')
    d.add_paragraph('口径说明：月度研究池不等于官方逐日成员。上述评价使用未复权报价，不含分红、费税、滑点、停牌拒单或资金约束的投资效果。候选模型仍须在同一现金账户比较扣费收益和回撤；正式投资期不参与本轮选择。')
    d.save(a.output); print(a.output)


if __name__=='__main__': main()
