"""Candidate calendar features shared by chronological export and inference adapter.

This module is not connected to the production API and never loads a model.
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import itertools, math
from transaction_history_features import prepare_event

VERSION='card-observed-calendar-context-v1'
FEATURE_NAMES=tuple(f'{scope}_{suffix}' for scope in ('card','merchant') for suffix in (
    'previous_calendar_month_observed_count','previous_calendar_month_observed_amount',
    'previous_calendar_month_observed_mean_amount','previous_calendar_month_observed_active_days',
    'observed_before_current_month','previous_calendar_month_has_observation'))+('previous_calendar_month_in_observed_dataset',)

def month(value):
    if not isinstance(value,str) or len(value)!=6 or not value.isascii() or not value.isdecimal():
        raise ValueError('Dataset months must be YYYYMM')
    date(int(value[:4]),int(value[4:]),1)
    return value

def previous_month(value):
    month(value);y,m=int(value[:4]),int(value[4:])
    return f'{y-1:04d}12' if m==1 else f'{y:04d}{m-1:02d}'

@dataclass(frozen=True,slots=True)
class CalendarEvent:
    tick:int
    month:str
    day:int
    card:str
    merchant:str
    amount:Decimal

def from_transaction(transaction):
    event=prepare_event('card',transaction)
    return from_prepared(event,transaction['통합승인금액'])

def from_prepared(event,raw_amount):
    day=date.fromordinal(event.tick//24)
    amount=Decimal(str(raw_amount))
    if not amount.is_finite() or amount<0:raise ValueError('Finite nonnegative amount required')
    return CalendarEvent(event.tick,f'{day.year:04d}{day.month:02d}',day.day,event.sender[1],event.recipient[1],amount)

class CalendarHistory:
    def __init__(self,dataset_months,*,tracked_entities=None):
        values=list(dataset_months)
        if not values or len(set(values))!=len(values):raise ValueError('Explicit unique dataset-month coverage required')
        self.dataset_months=frozenset(month(v) for v in values)
        if tracked_entities is not None and (set(tracked_entities)!={'card','merchant'} or any(not isinstance(v,str) for v in tracked_entities.values())):
            raise ValueError('Exactly one card and merchant scope required')
        self.tracked_entities=dict(tracked_entities) if tracked_entities is not None else None
        self.totals={'card':{},'merchant':{}};self.first={'card':{},'merchant':{}}
        self.last_tick=None;self.last_query_tick=None

    def snapshot(self,event):
        if self.tracked_entities is not None and self.tracked_entities!={'card':event.card,'merchant':event.merchant}:
            raise ValueError('Scoped history cannot score another entity')
        if self.last_tick is not None and event.tick<=self.last_tick:raise ValueError('History must precede scored bucket')
        if self.last_query_tick is not None and event.tick<self.last_query_tick:raise ValueError('Queries cannot move backward')
        self.last_query_tick=event.tick;previous=previous_month(event.month);covered=previous in self.dataset_months
        result=[]
        for scope,entity in [('card',event.card),('merchant',event.merchant)]:
            before=float(self.first[scope].get(entity,event.month)<event.month)
            if not covered:
                result.extend([math.nan,math.nan,math.nan,math.nan,before,math.nan]);continue
            t=self.totals[scope].get((previous,entity));n=t[0] if t else 0;amount=t[1] if t else Decimal(0)
            result.extend([n,float(amount),float(amount/n) if n else math.nan,t[2].bit_count() if t else 0,before,float(n>0)])
        result.append(float(covered))
        if len(result)!=13 or any(math.isinf(v) for v in result):raise ValueError('Calendar feature overflow')
        return tuple(result)

    def commit_bucket(self,events):
        if not events:raise ValueError('Empty bucket')
        tick=events[0].tick
        if any(e.tick!=tick for e in events) or (self.last_tick is not None and tick<=self.last_tick):
            raise ValueError('Commit requires one strictly later complete bucket')
        if self.last_query_tick is not None and tick<self.last_query_tick:raise ValueError('Cannot commit an older bucket')
        for e in events:
            if e.month not in self.dataset_months:raise ValueError('History month absent from declared dataset coverage')
        for e in events:
            for scope,entity in [('card',e.card),('merchant',e.merchant)]:
                if self.tracked_entities is not None and self.tracked_entities[scope]!=entity:continue
                key=(e.month,entity);t=self.totals[scope].setdefault(key,[0,Decimal(0),0])
                t[0]+=1;t[1]+=e.amount;t[2]|=1<<(e.day-1)
                self.first[scope][entity]=min(e.month,self.first[scope].get(entity,e.month))
        self.last_tick=tick

def serving_calendar_request(request,*,max_history_rows=20000):
    if not isinstance(request,dict) or set(request)!={'transaction','history','datasetMonths'}:
        raise ValueError('Candidate context request requires transaction, history, datasetMonths')
    history=request['history']
    if not isinstance(history,list) or len(history)>max_history_rows:raise ValueError('History limit exceeded; truncation forbidden')
    if not isinstance(request['datasetMonths'],list):raise ValueError('Explicit datasetMonths list required')
    target=from_transaction(request['transaction']);events=[from_transaction(r) for r in history]
    if any(e.tick>=target.tick for e in events):raise ValueError('Same-bucket/future history is forbidden')
    state=CalendarHistory(request['datasetMonths'])
    events.sort(key=lambda e:e.tick)
    for _,group in itertools.groupby(events,key=lambda e:e.tick):state.commit_bucket(list(group))
    return state.snapshot(target)
