"""Audit a domestic A-share buy, blocked exits, and gross cash entitlements in cents.

This narrow development ledger deliberately fails on ordinary sales; it is not a
portfolio backtester until FIFO dividend-tax settlement is implemented.
"""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP


def rounded(x):
    return int(Decimal(x).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def main_board_band(previous_close_cent):
    """Only the two ordinary, non-ex-date Shanghai main-board sessions in this audit."""
    if previous_close_cent <= 0:
        raise ValueError('missing reference close')
    return tuple(rounded(previous_close_cent * Decimal(r)) for r in ('0.90', '1.10'))


@dataclass(frozen=True)
class Dividend:
    symbol: str
    record: str
    ex: str
    pay: str
    yuan_per_share: Decimal

    def __post_init__(self):
        if not self.record < self.ex <= self.pay or self.yuan_per_share <= 0:
            raise ValueError('invalid dividend event')


class Account:
    def __init__(self, cash_cent, commission, min_fee_cent, transfer):
        if min(cash_cent, commission, min_fee_cent, transfer) < 0:
            raise ValueError('negative balance or rate')
        self.cash = cash_cent
        self.commission, self.min_fee, self.transfer = commission, min_fee_cent, transfer
        self.qty, self.last_mark, self.recorded, self.due, self.paid = {}, {}, {}, {}, set()
        self.open_lots = {}

    @property
    def receivable(self):
        return sum(self.due.values())

    def order(self, side, symbol, qty, signal, day, opening, limits, status):
        if side not in ('buy', 'sell') or not signal < day or qty <= 0 or qty % 100:
            raise ValueError('invalid main-board order or signal time')
        reason = None
        if status == 'suspended':
            reason = 'official_suspension'
        elif status != 'trading' or opening is None or not limits:
            reason = 'unverified_open_or_status'
        else:
            lo, hi = limits
            if not 0 < lo < hi or not lo <= opening <= hi:
                raise ValueError('opening price outside verified band')
            if (side == 'buy' and opening == hi) or (side == 'sell' and opening == lo):
                reason = 'adverse_open_limit'
            elif side == 'sell' and self.qty.get(symbol, 0) - self.open_lots.get((day, symbol), 0) < qty:
                reason = 'insufficient_sellable_shares'
        gross = commission = transfer = 0
        if reason is None:
            if side == 'sell':
                raise NotImplementedError('tax-lot sales outside this development fixture')
            gross = qty * opening
            commission = max(self.min_fee, rounded(gross * self.commission))
            transfer = rounded(gross * self.transfer)
            if gross + commission + transfer > self.cash:
                reason, gross, commission, transfer = 'insufficient_cash', 0, 0, 0
            else:
                self.cash -= gross + commission + transfer
                self.qty[symbol] = self.qty.get(symbol, 0) + qty
                key = day, symbol
                self.open_lots[key] = self.open_lots.get(key, 0) + qty
        return dict(date=day, signal_date=signal, symbol=symbol, side=side, requested=qty,
                    filled=0 if reason else qty, reason=reason or 'filled', gross_cent=gross,
                    commission_cent=commission, transfer_cent=transfer, stamp_cent=0,
                    slippage_cent=0, cash_after_cent=self.cash, shares_after=self.qty.get(symbol, 0))

    def register(self, event, day):
        if day != event.record or event in self.recorded:
            raise ValueError('wrong or duplicate registration')
        self.recorded[event] = self.qty.get(event.symbol, 0)

    def accrue(self, event, day):
        if day != event.ex or event not in self.recorded or event in self.due or event in self.paid:
            raise ValueError('wrong or duplicate ex-date accrual')
        self.due[event] = rounded(self.recorded[event] * event.yuan_per_share * 100)

    def pay(self, event, day):
        if day != event.pay or event not in self.due:
            raise ValueError('early, unaccrued, or duplicate payment')
        self.cash += self.due.pop(event)
        self.paid.add(event)

    def mark_close(self, symbol, close_cent, suspended=False):
        if suspended:
            if symbol not in self.last_mark:
                raise ValueError('no prior mark for suspended holding')
        elif close_cent is None or close_cent <= 0:
            raise ValueError('cannot carry a mark for an unexplained gap')
        else:
            self.last_mark[symbol] = close_cent

    def nav(self):
        return self.cash + self.receivable + sum(n * self.last_mark[s] for s, n in self.qty.items() if n)
