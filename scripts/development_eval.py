"""Blind issuance, then scoring on identical date/symbol keys across candidates."""
import numpy as np
import pandas as pd

from fetch_model_history import C


def training_rows(panel, year, head):
    cutoff = f'{year}-01-01'
    return (panel.date.lt(cutoff) & panel[head+'_date'].fillna('9999').lt(cutoff)
            & panel[head+'_y'].notna())


def prepare_exam(panel, year):
    cols = ['date','symbol','close','price_date','rank_date','entry_date','future_close','entry_open','exit_open','price_y','rank_y']
    exam = panel.loc[panel.date.str.startswith(str(year)),cols].copy().reset_index(drop=True)
    for head in ('price','rank'):
        inside = exam[head+'_date'].fillna('9999').le(f'{year}-12-31')
        exam[head+'_status'] = np.select([~inside, exam[head+'_y'].isna()], ['outside_window','missing_quote'], default='scored')
        values = ['price_y','future_close'] if head=='price' else ['rank_y','exit_open']
        exam.loc[~inside,values] = np.nan
    exam.loc[exam.entry_date.fillna('9999').gt(f'{year}-12-31'),'entry_open'] = np.nan
    return exam


def issue_order(frame, column):
    if frame[column].isna().any() or not np.isfinite(frame[column]).all(): raise ValueError('missing signal: '+column)
    order = frame[['date','symbol',column]].sort_values(['date',column,'symbol'],ascending=[True,False,True])
    order['position'] = order.groupby('date').cumcount()+1
    n = order.groupby('date').symbol.transform('size')
    order['quintile'] = 1+(5*(order.position-1)//n)  # 1 is strongest, on the issued set before seeing any label.
    return order.rename(columns={column:'score'})


def daily_rank(scored, min_names):
    # Tie-averaged ranks with Pearson correlation within each day. Ignore flat rank vectors.
    rs = scored.groupby('date')[['score','actual']].rank(method='average')
    rs -= rs.groupby(scored.date).transform('mean')
    parts = pd.DataFrame({'date':scored.date,'xy':rs.score*rs.actual,'xx':rs.score**2,'yy':rs.actual**2})
    sums = parts.groupby('date').sum(); denom = np.sqrt(sums.xx*sums.yy)
    n = scored.groupby('date').size()
    return (sums.xy/denom.where(denom.gt(0))).where(n.ge(min_names))


def score_year(exam, price_models, rank_models, year):
    prices=[]; ranks=[]; daily=[]; groups=[]; tops=[]; price_days=[]
    p = exam.price_status.eq('scored'); r = exam.rank_status.eq('scored')
    base = (exam.loc[p,'future_close']-exam.loc[p,'close']).abs()
    if not p.any() or not r.any(): raise ValueError('no scorable dates')
    for model in price_models:
        forecast = exam[model+'__price_yuan']
        if not np.isfinite(forecast).all() or forecast.le(0).any(): raise ValueError('invalid predicted price')
        err = (forecast[p]-exam.loc[p,'future_close']).abs(); rel = 100*err/exam.loc[p,'close']
        correct = np.sign(forecast[p]-exam.loc[p,'close']) == np.sign(exam.loc[p,'future_close']-exam.loc[p,'close'])
        prices.append(dict(year=year,model=model,issued=len(exam),scored=int(p.sum()),
                           missing_quote=int(exam.price_status.eq('missing_quote').sum()),outside_window=int(exam.price_status.eq('outside_window').sum()),
                           mae_yuan=err.mean(),median_ae_yuan=err.median(),p90_ae_yuan=err.quantile(.90),norm_mae_pct=rel.mean(),
                           norm_ratio_vs_unchanged=rel.mean()/(100*base/exam.loc[p,'close']).mean(),direction_accuracy_pct=100*correct.mean()))
        pdays = pd.DataFrame({'date':exam.loc[p,'date'],'error':err,'norm':rel}).groupby('date').agg(
            scored=('error','size'),mae_yuan=('error','mean'),norm_mae_pct=('norm','mean')).reset_index()
        price_days.append(pdays.assign(model=model,year=year))
    for model in rank_models:
        order = issue_order(exam,model+'__rank_score'); top = order[order.position.le(C['top_k'])].copy()
        top['model']=model; tops.append(top[['model','date','position','symbol','score']])
        order['actual'] = exam['rank_y']; s = order.loc[r.reindex(order.index)]
        ic = daily_rank(s,C['rank_min_names'])
        day = order.groupby('date').size().to_frame('issued')
        day['scored']=s.groupby('date').size().reindex(day.index,fill_value=0); day['rank_ic']=ic
        day['top_issued']=top.groupby('date').size(); day['top_scored']=s[s.position.le(C['top_k'])].groupby('date').size().reindex(day.index,fill_value=0)
        day['top_move_pct']=100*s[s.position.le(C['top_k'])].groupby('date').actual.mean()
        day['pool_move_pct']=100*s.groupby('date').actual.mean(); day['top_minus_pool_pp']=day.top_move_pct-day.pool_move_pct
        day=day.assign(year=year,model=model); daily.append(day.reset_index())
        bins=order.groupby(['date','quintile']).actual.agg(['size','count','mean']).reset_index()
        bins['move_pct']=100*bins['mean']; bins=bins.groupby('quintile').agg(issued=('size','sum'),scored=('count','sum'),
                                                    scored_days=('move_pct','count'),mean_daily_move_pct=('move_pct','mean')).reset_index()
        groups.append(bins.assign(model=model,year=year))
        ranks.append(dict(year=year,model=model,issued=len(order),scored=int(r.sum()),missing_quote=int(exam.rank_status.eq('missing_quote').sum()),
                          outside_window=int(exam.rank_status.eq('outside_window').sum()),days_issued=len(day),days_ic=int(ic.count()),
                          mean_rank_ic=ic.mean(),sd_rank_ic=ic.std(),positive_ic_days_pct=100*ic.dropna().gt(0).mean(),
                          top_issued=int(day.top_issued.sum()),top_scored=int(day.top_scored.sum()),
                          top_observed_days=int(day.top_move_pct.count()),mean_daily_top_move_pct=day.top_move_pct.mean(),
                          mean_daily_top_minus_pool_pp=day.top_minus_pool_pp.mean()))
    return (pd.DataFrame(prices),pd.DataFrame(ranks),pd.concat(daily,ignore_index=True),pd.concat(groups,ignore_index=True),
            pd.concat(tops,ignore_index=True),pd.concat(price_days,ignore_index=True))
