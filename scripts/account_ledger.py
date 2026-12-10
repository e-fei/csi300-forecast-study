"""A-share development ledger. Prices and balances are integer cents, tax lots are FIFO."""
import calendar
import datetime as dt
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal as D

from account_common import AC
from event_ledger import rounded


def anniversary(date,months):
    d=dt.date.fromisoformat(date); m=d.month-1+months; year=d.year+m//12; month=m%12+1
    return dt.date(year,month,min(d.day,calendar.monthrange(year,month)[1])).isoformat()


def taxrate(buy,sell):
    return D('.20') if sell<=anniversary(buy,1) else D('.10') if sell<=anniversary(buy,12) else D(0)


def costs(gross,date,side):
    transfer=AC['transfer_before' if date<AC['transfer_change'] else 'transfer_after']; stamp=AC['stamp_before' if date<AC['stamp_change'] else 'stamp_after']
    return dict(commission=max(AC['minimum_cent'],rounded(D(AC['commission'])*gross)),transfer=rounded(D(transfer)*gross),
                stamp=rounded(D(stamp)*gross) if side=='sell' else 0,slippage=rounded(D(AC['slippage_bp'])*gross/10000))


def reserve_orders(orders, closes, prior_cash, held, date, notes=None):
    """Reserve against last close's cash/slots; rejected orders never free a reservation."""
    occupied=set(held); available=prior_cash; submitted=[]
    for order in orders:
        s=order['symbol']; asked=order['requested']
        if order['side']=='sell':
            submitted.append(order); continue
        if order['side']!='buy' or asked<=0 or asked%100 or closes[s]<=0: raise ValueError('invalid reservation')
        cap=(11*int(closes[s])+9)//10  # Investor's price ceiling, not an exchange-published trading band.
        qty=asked; why='reserved'
        if s not in occupied and len(occupied)>=AC['slots']:
            qty=0; why='no_prior_slot'
        while qty:
            gross=qty*cap; debit=gross+sum(costs(gross,date,'buy').values())
            if debit<=available:
                submitted.append(dict(order,requested=qty,buy_cap_cent=cap));available-=debit;occupied.add(s);break
            qty-=100; why='reduced_to_prior_cash' if qty else 'no_prior_cash'
        if notes is not None: notes[s]=dict(submitted=qty,reservation=why,buy_cap_cent=cap)
    return submitted


def suspended_ex_mark(previous,events):
    if not events: return previous
    cash=sum((e['cash'] for e in events),D(0)); shares=sum((e['bonus']+e['cap'] for e in events),D(0))
    mark=rounded((D(previous)-100*cash)/(1+shares))
    if mark<=0: raise ValueError('invalid suspended ex-rights mark')
    return mark


@dataclass
class Lot:
    bought: str
    units: int
    available: str
    taxable_cent: D=field(default_factory=lambda:D(0))
    corporate_credit: bool=False

    def can_sell(self,day): return self.available<=day and (self.bought<day or self.corporate_credit)


class Book:
    def __init__(self):
        self.cash=AC['initial_cent']; self.lots=defaultdict(list); self.marks={}; self.dues={}; self.earned=[]; self.equity_log=[]

    def qty(self,s): return sum(l.units for l in self.lots.get(s,[]))
    def holds(self): return {s:self.qty(s) for s in self.lots if self.qty(s)}
    def valuation(self): return self.cash+sum(self.dues.values())+sum(n*self.marks[s] for s,n in self.holds().items())

    def transact(self,d,order,quote,band,member):
        side=order['side']; s=order['symbol']; asked=order['requested']; qty=asked; reason='filled'; opening=quote.open if quote else 0
        if d<=order['signal_date'] or asked<=0 or (side=='buy' and asked%100): raise ValueError('timing or invalid size')
        if side=='buy' and not member: reason='basket_exit_at_open'
        elif not quote: reason='no_open_quote'
        elif not band or not band[3] or not band[4]: reason='missing_published_limits'
        elif band[0]!=opening or not band[4]<=opening<=band[3]: reason='opening_source_conflict'
        elif (side=='buy' and opening>=band[3]) or (side=='sell' and opening<=band[4]): reason='adverse_open_limit'
        elif side=='buy' and 'buy_cap_cent' in order and opening>order['buy_cap_cent']: reason='above_buy_cap'
        elif side=='sell':
            sellable=sum(l.units for l in self.lots[s] if l.can_sell(d))
            if qty>sellable: qty=sellable; reason='part_unsellable' if qty else 'unsellable'
        elif side=='buy':
            while qty>0 and qty*opening+sum(costs(qty*opening,d,side).values())>self.cash: qty-=100
            if qty!=asked: reason='part_cash' if qty else 'insufficient_cash'
        if reason not in ('filled','part_cash','part_unsellable'): qty=0
        fee=dict(commission=0,transfer=0,stamp=0,slippage=0); tax=0; gross=qty*opening
        if qty:
            fee=costs(gross,d,side)
            if side=='buy':
                self.cash-=gross+sum(fee.values()); self.lots[s].append(Lot(d,qty,d))
            else:
                left=qty; liability=D(0)
                for lot in self.lots[s]:
                    if not lot.can_sell(d): continue
                    used=min(lot.units,left); liability+=used*lot.taxable_cent*taxrate(lot.bought,d); lot.units-=used; left-=used
                    if not left: break
                if left: raise AssertionError('FIFO underflow')
                tax=rounded(liability); self.cash+=gross-sum(fee.values())-tax
                self.lots[s]=[l for l in self.lots[s] if l.units]
        if self.cash<0: raise ValueError('negative available cash')
        return dict(**order,date=d,filled=qty,reason=reason,open_cent=opening,gross_cent=gross,**{k+'_cent':v for k,v in fee.items()},
                    dividend_tax_cent=tax,cash_after_cent=self.cash,shares_after=self.qty(s))

    def register(self,d,ev):
        s=ev['symbol']; lots=[(l,l.units) for l in self.lots.get(s,[]) if l.units]
        if not lots: return
        if ev['problem']: raise ValueError(f'{d} {s}: {ev["problem"]} {ev["notice"]}')
        self.earned.append((ev,lots)); self.equity_log.append(dict(date=d,symbol=s,event='record',units=sum(n for _,n in lots),cash_cent=0,due_cent=0,shares=0))

    def ex(self,d,listing):
        for ev,lots in self.earned:
            if ev['ex']!=d: continue
            s=ev['symbol']; k=(s,ev['record']); shares=sum(n for _,n in lots); cash=rounded(ev['cash']*shares*100); new=0
            if k in self.dues: raise ValueError('duplicate ex date')
            self.dues[k]=cash
            for l,n in lots:
                if n!=l.units: raise ValueError('intervening sale between record and ex needs explicit handling')
                l.taxable_cent+=100*(ev['cash']+ev['bonus'])
            amount=shares*(ev['bonus']+ev['cap'])
            if amount:
                if (s,d) not in listing: raise ValueError(f'actual bonus listing date required {s} {d} {ev["notice"]}')
                if amount!=int(amount): raise ValueError(f'fractional bonus requires entitlement source {s} {d}')
                new=int(amount); available=listing[s,d]; self.lots[s].append(Lot(d,new,available,corporate_credit=True))
            self.equity_log.append(dict(date=d,symbol=s,event='ex',units=shares,cash_cent=0,due_cent=cash,shares=new))

    def pay(self,d):
        for ev,lots in self.earned:
            if ev['pay']!=d: continue
            s=ev['symbol']; amount=self.dues.pop((s,ev['record'])); self.cash+=amount
            self.equity_log.append(dict(date=d,symbol=s,event='pay',units=sum(n for _,n in lots),cash_cent=amount,due_cent=-amount,shares=0))


class PrefundedBook(Book):
    def transact(self,d,order,quote,band,member):
        if order['side']=='buy' and not order.get('buy_cap_cent',0)>0: raise ValueError('buy was not prefunded')
        return super().transact(d,order,quote,band,member)
