"""Daily-bar decoding and a calendar-anchored historical control (standard library only)."""
import datetime as dt
import math
import struct
from dataclasses import dataclass
from decimal import Decimal


RECORD = struct.Struct('<5IfII')


@dataclass(frozen=True)
class Bar:
    open: int
    high: int
    low: int
    close: int
    amount: float
    volume: int

    def status(self):
        if (self.low <= 0 or not self.low <= self.open <= self.high or
                not self.low <= self.close <= self.high or self.volume < 0 or
                not math.isfinite(self.amount) or self.amount < 0):
            return 'invalid'
        return 'no_turnover' if self.volume == 0 or self.amount == 0 else 'usable'


def push(out, day, bar, prev):
    if prev is not None and day <= prev:
        raise ValueError(f'Duplicate or non-increasing daily date: {day}')
    out[day] = bar
    return day


def binary_bars(blob):
    if not blob or len(blob) % RECORD.size:
        raise ValueError('Absent or truncated 32-byte daily records')
    out, prev = {}, None
    for date, op, hi, lo, cl, amt, vol, _ in RECORD.iter_unpack(blob):
        day = dt.date(date // 10000, date // 100 % 100, date % 100).isoformat()
        prev = push(out, day, Bar(op, hi, lo, cl, amt, vol), prev)
    return out


def course_bars(blob, symbol):
    for enc in ('utf-8-sig', 'gb18030'):
        try:
            lines = [v.strip() for v in blob.decode(enc).splitlines() if v.strip()]
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('Unsupported text encoding')
    if (len(lines) < 4 or lines[0].split()[0] != symbol[2:] or lines[0].split()[-2:] != ['日线', '不复权']
            or lines[1].split() != ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
            or not lines[-1].startswith('#数据来源:通达信')):
        raise ValueError('Expected unadjusted TongdaXin daily export and documented columns')
    out, prev = {}, None
    for line in lines[2:-1]:
        d, op, hi, lo, cl, vol, amt = line.split()
        prices = [Decimal(v) * 100 for v in (op, hi, lo, cl)]
        if any(p != p.to_integral_value() for p in prices):
            raise ValueError('Unexpected index price precision')
        day = dt.date.fromisoformat(d.replace('/', '-')).isoformat()
        prev = push(out, day, Bar(*(int(p) for p in prices), float(amt), int(vol)), prev)
    return out


def coverage(bars, days, lo, hi):
    expected = set(days)
    counts = dict(sessions=len(days), usable=0, missing=0, invalid=0, no_turnover=0, off_calendar=0)
    gaps = []
    for day in days:
        kind = bars[day].status() if day in bars else 'missing'
        counts[kind] += 1
        if kind != 'usable':
            gaps.append((day, kind))
    for day in bars:
        if lo <= day <= hi and day not in expected:
            gaps.append((day, 'off_calendar'))
            counts['off_calendar'] += 1
    return counts, sorted(gaps)


def unchanged(bars, days, horizon):
    if horizon <= 0:
        raise ValueError('Non-positive horizon')
    for i, day in enumerate(days):
        signal = bars.get(day)
        if signal is None or signal.status() != 'usable':
            continue
        target = days[i + horizon] if i + horizon < len(days) else None
        truth = bars.get(target)
        status = ('outside_window' if target is None else 'scored' if truth and
                  truth.status() == 'usable' else 'no_target_quote')
        yield day, target, signal.close, truth.close if status == 'scored' else None, status
