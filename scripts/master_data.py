"""Historical MASTER adapter: inputs and day membership are independent of outcomes."""
import json
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
import pandas as pd

from build_lightgbm_labels import checked
from development_panel import FEATURES, aligned, labels, market_features, monthly_members, slice_bars, stock_features
from fetch_model_history import BASE, C, LOCK, ROOT, STOCK_ZIP, input_sources
from train_cutoff_candidates import historical_targets, mature

CFG = json.loads((ROOT / 'configs/master-history-v1.json').read_bytes())
COLS = ['open', 'high', 'low', 'close', 'volume', 'amount']


@dataclass
class Quotes:
    days: np.ndarray
    symbols: np.ndarray
    stock: np.ndarray    # usable, unadjusted OHLCVA on the exchange calendar
    index_close: np.ndarray
    member: np.ndarray   # preceding-month snapshot, never a label mask


def history():
    days, snapshots, missing, lock = input_sources()
    if missing or lock != json.loads(LOCK.read_bytes()) or days[-1] != CFG['last_test']:
        raise ValueError('historical dates/sources differ from the development lock')
    for boundary in ('first_train', 'fit_end', 'first_valid', 'valid_end', 'first_test'):
        if CFG[boundary] not in days:
            raise ValueError('unregistered non-session boundary: ' + boundary)
    if (days[days.index(CFG['fit_end'])+1], days[days.index(CFG['valid_end'])+1]) != (CFG['first_valid'], CFG['first_test']):
        raise ValueError('nonadjacent session boundaries')
    active, _ = monthly_members(days, snapshots)
    symbols = np.array(sorted(set().union(*active.values())))
    months = np.array([d[:7] for d in days]); member = np.zeros((len(days), len(symbols)), bool)
    for month, names in active.items():
        member[months == month] = np.isin(symbols, list(names))
    stock = np.empty((*member.shape, len(COLS)), np.float64)
    with ZipFile(checked(STOCK_ZIP, BASE['archive_sha256'])) as archive:
        paths = {s.replace('\\', '/').lower(): s for s in archive.namelist()}
        def bars(s):
            return aligned(slice_bars(archive.read(paths[f'{s[:2]}/lday/{s}.day']), days), days)
        for j, s in enumerate(symbols):
            stock[:, j, :] = bars(s)[COLS].to_numpy()
        index = bars(BASE['price_index']).close.to_numpy()
    return Quotes(np.asarray(days), symbols, stock, index, member)


def features(q):
    market = market_features(pd.Series(q.index_close, index=q.days))
    cube = np.empty((*q.member.shape, len(FEATURES)), np.float32)
    eligible = q.member.copy()
    for j in range(len(q.symbols)):
        bars = pd.DataFrame(q.stock[:, j], columns=COLS, index=q.days)
        cube[:, j] = stock_features(bars, market).to_numpy(np.float32)
        eligible[:, j] &= bars.close.rolling(21).count().eq(21).to_numpy() & market.notna().all(axis=1).to_numpy()
    if not np.isfinite(cube[eligible]).all():
        raise ValueError('incomplete current factor(s) for a signal-eligible stock')
    return cube, eligible


def archived(q, cube, eligible):
    repaired, _, path = historical_targets()
    i, j = np.nonzero(eligible)
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['features'], FEATURES)
        date, symbol, x = z['date'], z['symbol'], z['X']
        np.testing.assert_array_equal(q.days[i], date)
        np.testing.assert_array_equal(q.symbols[j], symbol)
        np.testing.assert_array_equal(cube[i, j], x)
        cube[i, j] = x  # original panel at eligible closes; raw reconstruction supplies other lag dates
    np.testing.assert_array_equal(repaired.date, date)
    np.testing.assert_array_equal(repaired.symbol, symbol)
    if not np.array_equal(mature(repaired, q.days.tolist(), CFG['rank_exit'], 'gross', 'exit', cutoff=CFG['last_test']), repaired.status.eq('ok')):
        raise ValueError('unverified repaired rank target')
    return repaired, pd.DataFrame({'date': date, 'symbol': symbol})


def scaling(days, cube, eligible):
    # No answer values enter this fit. Even the later of the two theoretical endpoints
    # of every fit-period signal used by the scaler must fall inside the fit period.
    last = list(days).index(CFG['fit_end']) - max(CFG['rank_exit'], CFG['price_horizon'])
    mask = (days >= CFG['first_train']) & (days <= days[last])
    x = cube[mask][eligible[mask]]
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('invalid training scaler input')
    sd = x.std(axis=0, dtype=np.float64); sd[sd == 0] = 1
    return x.mean(axis=0, dtype=np.float64).astype('float32'), sd.astype('float32'), str(days[last]), len(x)


def standardized(cube, mean, sd):
    x = (cube - mean) / sd
    if np.isinf(x).any():
        raise ValueError('infinite historical factor')
    np.nan_to_num(x, copy=False, nan=0.)
    return np.clip(x, -CFG['normalization_clip'], CFG['normalization_clip'], out=x)


def truths(q, repaired, start, end):
    """Build a single split with no access to price observations beyond its own end."""
    stop = list(q.days).index(end) + 1
    calendar = q.days[:stop].tolist(); dates = pd.Index(calendar)
    f = repaired[repaired.date.between(start, end)].copy().reset_index(drop=True)
    late = f.exit.gt(end)
    f.loc[late, ['exit', 'gross', 'status']] = ['9999', np.nan, 'outside_split']
    f['price_date'] = '9999'; f['price_y'] = np.nan; f['future_close'] = np.nan
    for s, rows in f.groupby('symbol', sort=False).indices.items():
        j = np.searchsorted(q.symbols, s)
        bars = pd.DataFrame(q.stock[:stop, j], columns=COLS, index=dates)
        price = labels(bars).loc[f.date.iloc[rows]]
        f.loc[rows, 'price_date'] = price.price_date.fillna('9999').to_numpy()
        f.loc[rows, ['price_y', 'future_close']] = price[['price_y', 'future_close']].to_numpy()
    for h, target, endpoint in [(CFG['price_horizon'], 'price_y', 'price_date'), (CFG['rank_exit'], 'gross', 'exit')]:
        good = mature(f, calendar, h, target, endpoint, cutoff=end)
        if not good.equals(f[target].notna()) or not np.isfinite(f.loc[good, target]).all():
            raise ValueError('invalid/mismatched outcome in ' + target)
    if not f.gross.notna().equals(f.status.eq('ok')) or not f.future_close.notna().equals(f.price_y.notna()):
        raise ValueError('inconsistent outcome availability')
    return f


def training_targets(q, repaired):
    stop = list(q.days).index(CFG['valid_end']) + 1
    y = np.full((stop, len(q.symbols), 2), np.nan, dtype=np.float32)
    stats = []
    for split, start, end in [('fit', CFG['first_train'], CFG['fit_end']), ('validation', CFG['first_valid'], CFG['valid_end'])]:
        f = truths(q, repaired, start, end)
        i = np.searchsorted(q.days, f.date); j = np.searchsorted(q.symbols, f.symbol)
        y[i, j, 0] = f.price_y * CFG['price_training_units_per_return']
        good = f.gross.notna(); g = f[good].groupby('date').gross
        y[i[good], j[good], 1] = (g.rank(method='average') - .5) / g.transform('size') - .5
        for h, t, e in [('price', 'price_y', 'price_date'), ('ranking', 'gross', 'exit')]:
            v = f[f[t].notna()]
            stats.append(dict(split=split, task=h, known_rows=len(v), dates=v.date.nunique(), first_signal=v.date.min(),
                              last_signal=v.date.max(), last_answer=v[e].max(), purged_boundary_rows=int(f[e].eq('9999').sum()),
                              unavailable_in_window=int((f[t].isna() & f[e].ne('9999')).sum())))
    return y, stats
