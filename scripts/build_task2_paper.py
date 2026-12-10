"""Build the English coursework paper with editable text and tables from frozen results."""
import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
EV, PR = ROOT/'evidence', ROOT/'private_runs'
FINAL = 'master-cutoff-20261129-a'
WIDTH = 16.7
BLACK = RGBColor.from_string('15191D')


def xml(tag, **attrs):
    n=OxmlElement(tag)
    for k,v in attrs.items(): n.set(qn(k),str(v))
    return n


def typeface(style, size, bold=False):
    style.font.name='Times New Roman';style.font.size=Pt(size);style.font.color.rgb=BLACK;style.font.bold=bold
    font=style._element.get_or_add_rPr().rFonts
    for k,v in [('ascii','Times New Roman'),('hAnsi','Times New Roman'),('eastAsia','Songti SC')]:
        font.set(qn('w:'+k),v)
    for k in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        font.attrib.pop(qn('w:'+k),None)


def body(d, text):
    return d.add_paragraph(text,style='Normal')


def heading(d,text):
    return d.add_paragraph(text,style='Heading 1')


def section_page(document, title):
    paragraph = heading(document, title)
    paragraph.paragraph_format.page_break_before = True


def sub(d,text):
    return d.add_paragraph(text,style='Heading 2')


def cap(d,n,title,note='',kind='Figure'):
    p=d.add_paragraph(style='Paper Caption');r=p.add_run(f'{kind} {n}. ');r.bold=True
    p.add_run(title)
    if note:p.add_run(' '+note)
    return p


def picture(d, assets, file, alt):
    p=d.add_paragraph(style='Paper Graphic')
    i=p.add_run().add_picture(str(assets/file),width=Cm(WIDTH))
    i._inline.docPr.set('descr',alt)


def matrix(d, headers, rows, widths, left=(0,)):
    t=d.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for col,w in zip(t.columns,widths): col.width=Cm(w*WIDTH/sum(widths))
    margins=xml('w:tblCellMar')
    for side,num in [('top',38),('bottom',38),('left',64),('right',64)]:margins.append(xml('w:'+side,**{'w:w':num,'w:type':'dxa'}))
    t._tbl.tblPr.append(margins)
    for k,row in enumerate([headers,*rows]):
        cells=t.rows[0].cells if k==0 else t.add_row().cells
        tr=t.rows[k]._tr.get_or_add_trPr();tr.append(xml('w:cantSplit'))
        if k==0:tr.append(xml('w:tblHeader',**{'w:val':1}))
        for i,(cell,val) in enumerate(zip(cells,row)):
            cell.width=Cm(widths[i]*WIDTH/sum(widths));cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];p.style='Paper Cell';p.alignment=WD_ALIGN_PARAGRAPH.LEFT if i in left else WD_ALIGN_PARAGRAPH.RIGHT
            r=p.add_run(str(val));r.bold=k==0
            if k==0 or k==len(rows):
                border=xml('w:tcBorders')
                if k==0:border.append(xml('w:top',**{'w:val':'single','w:sz':9,'w:color':'303840'}))
                border.append(xml('w:bottom',**{'w:val':'single','w:sz':5 if k==0 else 9,'w:color':'59636C'}))
                cell._tc.get_or_add_tcPr().append(border)
    return t


def note(d,text):
    return d.add_paragraph(text,style='Paper Note')


def setup():
    d=Document();s=d.sections[0];s.page_width=Cm(21);s.page_height=Cm(29.7)
    s.left_margin=s.right_margin=Cm(2.15);s.top_margin=Cm(1.83);s.bottom_margin=Cm(1.85);s.footer_distance=Cm(.8)
    normal=d.styles['Normal']; typeface(normal,11)
    f=normal.paragraph_format;f.line_spacing=1.105;f.space_after=Pt(4.5);f.widow_control=True
    for name,sz,top,bottom in [('Title',21,0,6),('Heading 1',15,3,5),('Heading 2',12.5,7,3)]:
        st=d.styles[name];typeface(st,sz,True);pf=st.paragraph_format;pf.space_before=Pt(top);pf.space_after=Pt(bottom);pf.line_spacing=1.04
        pf.keep_with_next=True
        if name=='Title':pf.alignment=WD_ALIGN_PARAGRAPH.CENTER
        pr=st._element.get_or_add_pPr()
        for n in list(pr):
            if n.tag==qn('w:pBdr'):pr.remove(n)
    for name,sz,spacing,before,after in [('Paper Caption',9.6,1.04,4,3.5),('Paper Note',9.3,1.03,2,5),
                                       ('Paper Cell',10,1.01,0,0),('Paper Graphic',10,1,3,0),
                                       ('Paper Author',11.3,1.07,1,11),('Reference',9.3,1.02,0,2)]:
        st=d.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH);st.base_style=normal;typeface(st,sz)
        pf=st.paragraph_format;pf.line_spacing=spacing;pf.space_before=Pt(before);pf.space_after=Pt(after)
        if name in ('Paper Author','Paper Graphic'):pf.alignment=WD_ALIGN_PARAGRAPH.CENTER
        if name=='Reference':pf.left_indent=Cm(.55);pf.first_line_indent=Cm(-.55)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=xml('w:fldSimple',**{'w:instr':'PAGE'});footer._p.append(field)
    d.core_properties.title='Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares'
    d.core_properties.subject='Machine Learning Investment Coursework, Task 2'
    d.core_properties.comments=''
    return d


def fmt(x,n=2,signed=False):
    return (f'{x:+,.{n}f}' if signed else f'{x:,.{n}f}').replace('-','−')


def add_project_link(document, label, url):
    paragraph = document.add_paragraph(style='Paper Author')
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    caption = paragraph.add_run(label + '   ')
    caption.bold = True
    caption.font.size = Pt(10)
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), document.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    appearance = OxmlElement('w:rPr')
    appearance.append(xml('w:color', **{'w:val': '205B59'}))
    appearance.append(xml('w:u', **{'w:val': 'single'}))
    appearance.append(xml('w:sz', **{'w:val': '20'}))
    run.append(appearance)
    display = OxmlElement('w:t')
    display.text = url.removeprefix('https://')
    run.append(display)
    link.append(run)
    paragraph._p.append(link)
    return paragraph


def build(assets, output, author, author_class, student_id, repo_url, site_url):
    d=setup();d.core_properties.author=author
    d.add_paragraph('Five-Day Price Prediction and Portfolio Selection\nin CSI 300 A-Shares',style='Title')
    name = d.add_paragraph(style='Paper Author')
    name.paragraph_format.space_after = Pt(0)
    name.add_run(author).bold = True
    mark = name.add_run('*')
    mark.font.superscript = True
    affiliation = d.add_paragraph(style='Paper Author')
    affiliation.paragraph_format.space_after = Pt(0)
    affiliation.add_run(author_class + '   ·   Student ID ' + student_id).font.size = Pt(10)
    credit = d.add_paragraph(style='Paper Author')
    credit.paragraph_format.space_after = Pt(2)
    credit.add_run('* Sole author. Contribution: 100%.').font.size = Pt(9.5)
    add_project_link(d, 'GitHub', repo_url)
    add_project_link(d, 'Project website', site_url).paragraph_format.space_after = Pt(6)
    p=d.add_paragraph(style='Normal');p.paragraph_format.left_indent=p.paragraph_format.right_indent=Cm(.45)
    p.add_run('Abstract. ').bold=True
    p.add_run('A model can forecast relative winners in a falling market and still lose money after trading costs. We examine this distinction using LightGBM and a market-guided stock Transformer (MASTER) on point-in-time eligible mainland Chinese equities. Each model predicts both a five-session closing price and a separate holding-period return rank. Across 60,635 priced stock-days, the equal-weight forecast attains a mean absolute error of CNY 1.8430, versus 1.8448 for an unchanged-price forecast. A date-block interval for the improvement includes zero. In a 252-session, CNY 100,000 simulation, the prespecified LightGBM ranking strategy returns −0.33% net, outperforming the CSI 300 Total Return Index by 8.49 percentage points. A simple momentum rule earns 8.59% with an 18.66% drawdown. After observing the evaluation period, blending momentum with LightGBM produces 9.84% with a 10.00% drawdown. Historical replays show why this last result requires qualification. The same blend loses 23.18% in 2022.')
    heading(d,'1   Research question and data')
    body(d,'The investment task requires an absolute ending balance, a benchmark comparison and control of peak-to-trough loss. These criteria reward different decisions. A price regressor is judged on every eligible stock with an observed future close, while a portfolio holds at most ten names and trades in lots of 100 shares. We therefore measure forecast error in yuan, daily cross-sectional ranking skill, and the net value of executable orders.')
    body(d,'Gu, Kelly and Xiu [5] identify momentum, liquidity and volatility as important signal families in equity returns. Table 1 uses daily price and trading activity to represent these families in the A-share market. We compare a tree model that splits on current factor values [1] with a Transformer that learns from their time paths and from other stocks [2]. Both face the same transaction costs, information cutoff and capital budget.')
    sub(d,'1.1   Market observations and eligibility')
    body(d,'We downloaded the TongdaXin daily archive [4] and parsed unadjusted open, high, low, close, volume and turnover. The historical universe uses the last complete CSI 300 membership observation of the preceding month. For the formal period, we roll forward the 9 October 2025 constituent snapshot through three effective changes. The resulting daily lists agree with all 252 subscription/redemption baskets of ETF 510330 and with 20 additional full constituent snapshots. The account trades the eligible Shanghai and Shenzhen main-board subset.')
    body(d,'Across 62,130 main-board constituent stock-days, 104 are suspended. The other 62,026 have corroborated unadjusted open and close prices and published price limits in the Ricequant bundle. Cash dividends, share distributions and listing dates enter the ledger separately. This permits evaluation against the actual unadjusted future close while crediting distributions to investors who held the stock on the record date.')
    cap(d,1,'Information available at the signal close.','C denotes the unadjusted stock close and I the CSI 300 price index.','Table')
    matrix(d,['Factor group','Count','Representative constructions'],[
        ['Trend',6,'1-, 5-, 10- and 20-session returns and distance to 5- and 20-session price means'],
        ['Risk and range',6,'5- and 20-session volatility, high–low range, closing position and downside variation'],
        ['Trading activity',4,'Log ratios of recent share volume and traded value to their 20-session means'],
        ['Market state',4,'1-, 5- and 20-session returns of I and its 20-session realized volatility']],[3.45,1.25,12],left=(0,2))
    note(d,'For example, the momentum signal is C(t)/C(t−20) − 1. Only information observable by the signal close is used to form the daily eligible set and compute its scores.')

    for paragraph in d.paragraphs:
        if paragraph.style.name == 'Normal':
            paragraph.paragraph_format.line_spacing = 1.01
            paragraph.paragraph_format.space_after = Pt(3)
    section_page(d,'2   Forecast targets and model architectures')
    body(d,'On session t, the price model estimates a five-session return from stock i’s closing features. Applying this return to the current close yields a forecast in yuan per share.')
    e=d.add_paragraph(style='Paper Note');e.alignment=WD_ALIGN_PARAGRAPH.CENTER
    equation = [('r', False), ('i,t', True), (' = C', False), ('i,t+5', True),
                (' / C', False), ('i,t', True), (' − 1,         Ĉ', False), ('i,t+5', True),
                (' = C', False), ('i,t', True), (' [1 + f', False), ('p', True),
                ('(X', False), ('i,t', True), (')].', False)]
    for token, is_subscript in equation:
        term = e.add_run(token)
        term.italic = True
        term.font.subscript = is_subscript
    e.add_run('       (1)')
    body(d,'The selection target values a share bought at the t+1 open and marked at the t+6 open, including cash and share entitlements. Its label is the daily midrank percentile minus one half. Missing quotes or unresolved corporate actions exclude a label from fitting and scoring. Every stock eligible at the signal close still receives a forecast.')
    picture(d,assets,'architecture.png','Project-specific architectures of LightGBM and MASTER; each pipeline fits price and ranking targets separately.')
    cap(d,1,'Model architectures used in this study.','Price and ranking models have independent parameters. The MASTER gate shares 16 weights across eight sessions. Both diagrams follow the local implementations of [1, 2].')
    sub(d,'2.1   Gradient-boosted trees and market-guided attention')
    body(d,'LightGBM [1] sequentially fits trees under squared loss. Splits on the 20 factors can capture momentum conditional on volatility. Both regressors use 80 rounds, learning rate 0.035, at most 15 leaves, at least 300 observations per leaf, L2 penalty 10 and seed 73.')
    body(d,'MASTER [2] gates 16 stock factors at all eight steps using the latest four market factors. Within-stock attention learns time patterns, and cross-stock attention incorporates eligible peers at each step. Temporal pooling and a linear decoder produce one score. We train the authors’ MIT-licensed core (revision de8f5855) from scratch with our point-in-time loader, masks and targets. Training means fill missing lags, and standardized inputs are clipped to ±5 using training statistics.')
    sub(d,'2.2   Training and compute')
    body(d,'Historical MASTER fits expand from January 2018. For each 2022–2024 test year, fitting ends in September of the preceding year and its fourth quarter selects the epoch. Targets crossing either boundary are removed. Adam uses a learning rate of 10⁻⁵, dropout 0.5, gradient-norm cap 1, and at most eight epochs with patience two. One update processes one day’s eligible cross-section. Two NVIDIA A800-SXM4-80GB GPUs ran 120 fits across three years, four architecture settings, five seeds and two targets.')
    body(d,'For the formal cutoff, each full-model seed uses the median best epoch from its three historical folds. Ten Mac CPU fits took 42 epochs in total. The final training sets contained 492,872 price labels and 490,746 rank labels realized by the close of 10 October 2025. Five seed prices are averaged in yuan. Five rank scores are converted to same-day percentiles before averaging. The tree–Transformer blend weights the two model families equally.')

    section_page(d,'3   Decision protocol and forecast evaluation')
    sub(d,'3.1   From a closing signal to an executable order')
    body(d,'All formal accounts start with CNY 100,000 at the close of 10 October 2025. Parameters remain frozen through 23 October 2026. The first signal can trade on 13 October 2025. Every fifth session the strategy retains eligible holdings in the top 20 and fills from the top 10. At most two ranked laggards are rotated out per decision. Ineligible stocks must exit. Ties are resolved by stock code. Counterfactual accounts differ in their scores but share this execution rule.')
    body(d,'The equity budget is the smaller of 100% and the training-period median index volatility divided by current trailing 20-session volatility. The index is the CSI 300 Total Return Index (H00300). Each slot receives one tenth of that budget. Prior-close cash and free slots determine buy orders. Same-open sales cannot fund them. Orders reserve fees and cap the buy price at 110% of the previous close. Suspension, missing limits or an adverse opening limit may prevent a fill. Purchases respect board lots and T+1 availability.')
    body(d,'The account charges 3 basis points (bp) commission with a CNY 5 minimum per filled order, 5 bp one-way slippage, date-specific transfer fees, sell-side stamp duty and applicable dividend tax. Daily assets equal cash, marked shares and dividend receivables. Period-end holdings are marked to the last close. Excess return is net cumulative portfolio return less the H00300 return, expressed in percentage points (pp).')
    sub(d,'3.2   Five-session closing-price forecasts')
    body(d,'We issued 61,895 stock-day forecasts. Of these, 60,635 have a verified five-session closing price within the period. Table 2 compares identical observations. RankIC is evaluated separately as the mean daily Spearman correlation between the score and the realized holding-period return. In total, 60,369 stock-days across 246 dates qualify.')
    cap(d,2,'Absolute five-session closing-price error, in CNY per share.','Lower is better. Corporate-action status uses the five-session forecast horizon.','Table')
    price=pd.read_csv(PR/FINAL/'five-day-price.csv').set_index(['model','subset'])
    labels={'unchanged':'No change','ridge':'Ridge','lightgbm':'LightGBM','master':'MASTER','fusion':'50:50 blend'}
    matrix(d,['Predictor','MAE','Median |error|','90th pct. |error|','MAE, action¹'],[
        [labels[k],fmt(price.loc[(k,'all'),'mae_yuan'],4),fmt(price.loc[(k,'all'),'median_abs_error_yuan'],4),
         fmt(price.loc[(k,'all'),'p90_abs_error_yuan'],4),fmt(price.loc[(k,'ex_action'),'mae_yuan'],4)] for k in labels],[3.4,2,3.8,3.9,3.6])
    note(d,'¹ 2,070 stock-days include an ex-date. The unchanged-price baseline uses the signal-day close.')
    picture(d,assets,'price.png','Five-day forecast and actual close for stock 600036, and paired block intervals for four predictors.')
    cap(d,2,'Illustrative prices and paired uncertainty.','Panel (a) aligns each prediction to its target session. The example ticker was used in development. Panel (b) gives 95% intervals using 2,000 circular resamples of 10 consecutive signal dates, retaining the full cross-section within each date. Positive values favor the model.')
    body(d,'The blend improves MAE by CNY 0.0018 per share. Its paired 95% interval [−0.0061, 0.0092] spans zero. On 10 October, for example, LightGBM predicted CNY 40.06 for China Merchants Bank on 17 October, against a signal close of 40.18 and an eventual close of 41.59.')

    section_page(d,'4   Net investment performance and drawdown')
    body(d,'Table 3 reports the original five accounts under a common capital constraint and transaction model. The prespecified LightGBM ranker has the strongest daily RankIC (0.0722) yet ends CNY 325.31 below its initial deposit. Its positive excess return reflects a smaller loss than the dividend-inclusive index. Momentum is the only original account to grow capital. Its 18.66% drawdown is approximately twice that of the ranking tree.')
    cap(d,3,'Original accounts, 10 October 2025 to 23 October 2026.','Return and maximum drawdown (MDD) are percentages. Excess is against H00300. RankIC is a correlation.','Table')
    acc=pd.read_csv(PR/FINAL/'five-accounts.csv').set_index('model')
    ranks=pd.read_csv(PR/FINAL/'rank-scores.csv').set_index('model')
    mnames={'repaired':'LightGBM rank','price_head':'LightGBM price¹','master':'MASTER rank','fusion':'50:50 rank blend','momentum20':'20-day momentum'}
    mrows=[[v,fmt(acc.loc[k,'final_yuan']),fmt(acc.loc[k,'return_pct'],2,True),fmt(acc.loc[k,'excess_pp'],2,True),
            fmt(acc.loc[k,'max_dd_pct']),fmt(ranks.loc[k,'mean_daily_rank_ic'],4)] for k,v in mnames.items()]
    b=acc.iloc[0];mrows.append(['CSI 300 total return',fmt(100000*(1+b.benchmark_pct/100)),fmt(b.benchmark_pct,2,True),'0.00',fmt(b.benchmark_max_dd_pct),'—'])
    matrix(d,['Account','End assets (CNY)','Net (%)','Excess (pp)','MDD (%)','RankIC'],mrows,[4.1,3.2,2.1,2.5,2.5,2.3])
    note(d,'¹ Ranks by the forecast close-to-close return. The ranking tree instead targets the tradable open-to-open holding period. The index row scales a published index to the same starting capital.')
    picture(d,assets,'accounts.png','Daily net assets and drawdown for the five original accounts and the CSI 300 Total Return Index.')
    cap(d,3,'Daily assets and drawdowns under the original strategies.','Drawdown is the relative decline from the running peak of each curve. Accounts include taxes, fees and slippage. The benchmark includes dividends.')
    body(d,'Portfolio weights help explain the gap between ranking skill and account returns. RankIC weights all eligible stocks equally, whereas the momentum account holds at most ten and invests an average of 57.89% of its assets in stocks. The ranking tree averages 62.90% equity exposure, records 904.87% one-way turnover, and incurs CNY 3,281.78 in total trading frictions and taxes. Its excess return therefore reflects cash exposure as well as stock selection. At a zero risk-free rate, the annualized daily Sharpe ratios are −0.002 for the tree and 0.479 for momentum.')
    sub(d,'4.1   Replaying the largest drawdown')
    body(d,'The ranking tree fell from CNY 101,813.84 on 27 October 2025 to 92,030.60 on 30 June 2026. It did not regain the peak before the evaluation ended. Across the 32 execution dates in this interval, 195 orders can be traced to the previous close. Summing each stock’s change in value, sales less purchases, entitlements and costs explains the full CNY 9,783.24 loss. Trading frictions contributed CNY 1,989.41. Stock 600036 made the largest negative contribution (CNY 1,247.33).')
    body(d,'The worst execution day by percentage loss was 14 January 2026. The 13 January signal ranked 600600 second and 002352 third. The next open bought 100 and 200 shares respectively and sold two lower-ranked holdings. The four fills cost CNY 44.86. At the close, cash of CNY 33,948.27 plus stocks worth CNY 63,360.00 gave CNY 97,308.27, a daily loss of CNY 763.86. The offline replay exposes the same steps for every execution date in the drawdown.')

    section_page(d,'5   Historical ablations and robustness')
    sub(d,'5.1   What do the Transformer modules contribute?')
    body(d,'We crossed market gating on/off with cross-stock attention on/off, holding features, loss, split and seeds fixed. Disabling the gate sets its multipliers to one. Disabling peer attention restricts each stock to itself. Table 4 shows rank correlations after pooling all five seeds. In 2024 both modules improve the full ensemble relative to removing either one. In 2022 both single removals score higher. The sign depends on the historical window.')
    history=pd.read_csv(EV/'master-matrix-20261129-a/history-scores.csv')
    h=history[history.seed.eq('ensemble')].set_index(['variant','year'])
    cap(d,4,'Daily RankIC of the MASTER ablation ensembles.','Each cell uses the same annual test universe and averages the five seed percentiles before scoring.','Table')
    matrix(d,['Configuration','Market gate','Peer attention','2022','2023','2024'],[
        [v,g,pe,*[fmt(h.loc[(k,y),'mean_daily_rank_ic'],4) for y in (2022,2023,2024)]]
        for k,v,g,pe in [('full','Full MASTER','On','On'),('no_market','No market gate','Off','On'),('no_peers','No peer mixing','On','Off'),('neither','Both removed','Off','Off')]],[4,2.7,3.1,2.3,2.3,2.3])
    body(d,'The full ensemble’s 95% date-block intervals for RankIC are [0.001, 0.073], [0.024, 0.085] and [0.041, 0.135] in chronological order. In 2024 the interaction, full − no gate − no peers + neither, is +0.0063. These intervals describe the full model. They do not establish significance for differences between ablations. In the earlier tree feature ablation, removing trend inputs lowered RankIC in all three years (by 0.0113, 0.0320 and 0.0041). This ablation used the development tree before the rank-label repair.')
    body(d,'Performance also varies with initialization. In a descriptive replay of the five individual MASTER seeds, none earned a positive formal-period return. Seed 1 had the strongest RankIC (0.0604) and seed 4 the smallest price MAE (CNY 1.8352). The registered account uses all five seeds.')
    sub(d,'5.2   How much can execution change the conclusion?')
    body(d,'We replayed three fixed rankers under three execution settings for each of three years. The cost stress doubles both the commission rate and minimum and raises one-way slippage from 5 to 10 bp. The interval test changes five-session to ten-session rebalancing at original costs. Holdings and cash evolve anew in each replay. All 6,534 closing balances and 6,727 orders reconciled, with zero difference in end-of-day assets to the cent.')
    cap(d,5,'Historical net return (%) by cost and trading interval.','Each year restarts at CNY 100,000. Within each year the entries are five-session base / double cost / ten-session base cost.','Table')
    sens=pd.read_csv(EV/'history-sensitivity-20261209-a/comparison.csv').set_index(['model','year','scenario'])
    matrix(d,['Ranker','2022','2023','2024'],[[label,*[' / '.join(fmt(sens.loc[(k,y,sc),'return_pct'],1) for sc in ('base','double_cost','ten_sessions')) for y in (2022,2023,2024)]] for k,label in [('repaired_labels','LightGBM rank'),('master','MASTER rank'),('mom75_lowvol25','Momentum + low vol.')]], [4.4,4.1,4.1,4.1])
    body(d,'Higher costs reduced all nine matched annual returns by 2.04–4.81 pp. Slower trading helped the 2022 MASTER account by 6.91 pp but reduced the 2023 LightGBM return by 11.56 pp. A separate 36-account test varied ranker, exposure and discretionary exits. With dynamic exposure, limiting LightGBM to two rank exits lifted 2023 return from 7.71% to 26.44%. In 2024 it raised return from 32.96% to 35.65% while also raising drawdown from 5.86% to 6.60%.')
    sub(d,'5.3   Did MASTER replacements pay for themselves?')
    body(d,'On 137 of 147 scheduled dates we can match actual purchases of new holdings with sales of names removed for rank. Seven dates lacked one side and three lacked an in-year exit price. We weight each side’s five-session forward return by filled value, subtract the two actual cost rates and weight dates by the smaller side’s notional. The net replacement spread was +0.416 pp in 2022, −0.316 pp in 2023 and −0.330 pp in 2024. Only 61 dates had a positive net spread. Retained holdings, resizing and forced exits contribute separately to the total account return.')

    section_page(d,'6   Post-period exploration')
    body(d,'After seeing the original returns, we retrained the MASTER ranker at seed 0. A 12-epoch squared-loss fit returned −2.73% alone, and an eight-epoch pairwise loss returned −1.92%. We then tested whether combining signals improved the trade-off. Figure 4 shows all nine accounts in the final comparison. Two-way blends give 75% weight to momentum. The three-way blend gives it 50% and each model 25%. Half-risk variants halve the equity budget after a negative 20-session index return.')
    picture(d,assets,'exploration.png','All nine post-period exploratory accounts, with net return and maximum drawdown shown on separate axes.')
    cap(d,4,'Exploratory outcomes on the already-observed formal period.','LGB denotes the repaired LightGBM ranker. The exploratory MASTER signal uses a 12-epoch, seed-0 MSE fit. Low volatility favors low trailing 20-session volatility. The downside variant favors low downside variation.')
    body(d,'The LightGBM–momentum blend ends at CNY 109,836.05 (+9.84%, 18.65 pp above H00300) with 10.00% drawdown. The MASTER–momentum blend earns 8.71% with 8.39% drawdown. The rule-only low-volatility blend earns 8.47%, only 0.12 pp below pure momentum, while reducing drawdown from 18.66% to 8.47%. In the three historical years the comparable LightGBM blend earns −23.18%, −0.66% and +17.87%. These figures use the repaired tree in every year; an earlier historical comparison had inadvertently used the predecessor’s rankings.')
    sub(d,'6.1   Conclusions and limitations')
    body(d,'The clearest original result is that relative stock selection and absolute growth can diverge. LightGBM ranked holding-period returns better than MASTER in the formal window, but both lost capital. The exploratory blends show one way to combine a learned ranking with recent price strength. Their design used the formal results, so they need a genuinely subsequent period to test generalization. The first three original account outcomes were also known before the final MASTER fits, although its comparison rules were already fixed.')
    body(d,'Daily opening prices cannot establish queue priority or market impact. Historical monthly membership observations, later-retrieved data archives and event reconstruction leave residual uncertainty. Truncating raw data on six formal dates reproduced all 1,473 sampled prices, scores and ranks. Qlib 0.9.7 [3] independently reproduced daily RankIC and compounded drawdown for all five accounts. A separate cent-denominated ledger reconciled 1,260 closing balances and 1,512 orders. These checks establish consistency of this simulation within its assumptions.')
    sub(d,'References')
    for txt in [
        '[1] G. Ke, Q. Meng, T. Finley, et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30, 2017.',
        '[2] T. Li, Z. Liu, Y. Shen, X. Wang, H. Chen, and S. Huang. MASTER: Market-Guided Stock Transformer for Stock Price Forecasting. AAAI, 2024. doi:10.1609/aaai.v38i1.27767.',
        '[3] X. Yang, W. Liu, D. Zhou, J. Bian, and T.-Y. Liu. Qlib: An AI-oriented Quantitative Investment Platform. arXiv:2009.11189, 2020.',
        '[4] TongdaXin. Shanghai and Shenzhen daily data archive, 27 Nov 2026. tdx.com.cn/article/vipdata.html. Additional sources: Ricequant November 2026 bundle, CSI index series and constituent notices, and ChinaAMC ETF 510330 basket disclosures.',
        '[5] S. Gu, B. Kelly, and D. Xiu. Empirical Asset Pricing via Machine Learning. Review of Financial Studies 33(5), 2223–2273, 2020. doi:10.1093/rfs/hhaa009.']:
        d.add_paragraph(txt,style='Reference')
    output.parent.mkdir(exist_ok=True,parents=True);d.save(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('assets',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--author', required=True)
    p.add_argument('--author-class', required=True)
    p.add_argument('--student-id', required=True)
    p.add_argument('--repo-url', required=True)
    p.add_argument('--site-url', required=True)
    args = p.parse_args()
    build(args.assets, args.output, args.author, args.author_class, args.student_id, args.repo_url, args.site_url)
