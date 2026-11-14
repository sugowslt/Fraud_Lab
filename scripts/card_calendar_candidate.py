"""Label-free request adapter for the frozen calendar TabM candidate.

This module does not promote or replace the existing service model. Raw keys
identify the relevant histories; they never enter neural input columns.
"""
from dataclasses import dataclass
import hashlib, itertools, math
import numpy as np
from transaction_history_features import Entity, TransactionHistory, prepare_event
from card_calendar_features import CalendarHistory, FEATURE_NAMES, from_prepared

MAX_HISTORY_ROWS=40000  # Observed source upper bound: card8899 + merchant28601 <40000.

@dataclass(frozen=True)
class CardCandidateInputs:
    numerical: np.ndarray
    categorical: np.ndarray
    observed_context: dict
    input_support: dict
    feature_snapshot: dict


class ScopedCardHistory(TransactionHistory):
    """Retain only the two entities queried by the card feature schema."""
    def __init__(self,target):
        super().__init__('card');self.target=target

    def commit_bucket(self,events):
        if not events:raise ValueError('Empty bucket')
        tick=events[0].tick
        if any(e.tick!=tick for e in events) or (self.last_tick is not None and tick<=self.last_tick):
            raise ValueError('Commit requires one strictly later complete bucket')
        if self.last_query_tick is not None and tick<self.last_query_tick:raise ValueError('Older bucket forbidden')
        for event in sorted(events,key=lambda e:(e.sender,e.recipient,e.amount,e.channel,e.kind)):
            if event.sender==self.target.sender:
                if event.sender not in self.outgoing:self.outgoing[event.sender]=Entity()
                self.outgoing[event.sender].add(event,event.recipient)
            if event.recipient==self.target.recipient:
                if event.recipient not in self.incoming:self.incoming[event.recipient]=Entity()
                self.incoming[event.recipient].add(event,event.sender)
        self.last_tick=tick


def build_inputs(request, preprocessor, *, max_history_rows=MAX_HISTORY_ROWS):
    if not isinstance(request,dict) or set(request)!={'transaction','history','datasetMonths'}:
        raise ValueError('Exact transaction/history/datasetMonths request required')
    rows=request['history'];months=request['datasetMonths']
    if not isinstance(rows,list) or len(rows)>max_history_rows:
        raise ValueError('History exceeds supported size; silent truncation is forbidden')
    if not isinstance(months,list) or not 1<=len(months)<=120:
        raise ValueError('Explicit observed dataset-month coverage is required')
    target=prepare_event('card',request['transaction'])
    target_calendar=from_prepared(target,request['transaction']['통합승인금액'])
    events=[]
    for row in rows:
        event=prepare_event('card',row)
        if event.tick>=target.tick:
            raise ValueError('Same-hour and future history are forbidden')
        if event.sender==target.sender or event.recipient==target.recipient:
            events.append((event,from_prepared(event,row['통합승인금액'])))
    events.sort(key=lambda e:e[0].tick)
    state=ScopedCardHistory(target)
    calendar=CalendarHistory(months,tracked_entities={'card':target.sender[1],'merchant':target.recipient[1]})
    for _,group in itertools.groupby(events,key=lambda e:e[0].tick):
        bucket=list(group);state.commit_bucket([e[0] for e in bucket]);calendar.commit_bucket([e[1] for e in bucket])
    values=(*state.snapshot(target),*calendar.snapshot(target_calendar))
    if len(values)!=134 or len(preprocessor.numerical_names)!=134 or preprocessor.numerical_names[121:]!=list(FEATURE_NAMES):
        raise ValueError('Frozen134-column calendar schema required')
    codes=[1 if v is None or v=='' else mapping.get(v,0)
           for v,mapping in zip(target.categories,preprocessor.state['category_mappings'])]
    numerical=np.asarray([values],dtype=np.float32);categorical=np.asarray([codes],dtype=np.uint32)
    if np.isinf(numerical).any():raise ValueError('Feature overflow')
    card=state.outgoing.get(target.sender);merchant=state.incoming.get(target.recipient)
    null=lambda value:None if math.isnan(value) else float(value)
    observed={'history_rows_supplied':len(rows),'relevant_history_rows_used':len(events),
              'card_past_transaction_count':card.n if card else 0,'merchant_past_transaction_count':merchant.n if merchant else 0,
              'card_previous_calendar_month_observed_count':null(values[121]),
              'card_previous_calendar_month_observed_amount':null(values[122]),
              'merchant_previous_calendar_month_observed_count':null(values[127]),
              'merchant_previous_calendar_month_observed_amount':null(values[128]),
              'previous_calendar_month_in_observed_dataset':bool(values[133]),
              'history_scope':'Supplied retained transactions; not a verified complete external ledger',
              'evidence_type':'observed_history_not_causal_model_explanation'}
    support={'card_cold_start':card is None,'merchant_cold_start':merchant is None,
             'missing_numerical_fields':[n for n,v in zip(preprocessor.numerical_names,values) if math.isnan(v)],
             'unknown_categories':[n for n,c in zip(preprocessor.categorical_names,codes) if c==0],
             'missing_categories':[n for n,c in zip(preprocessor.categorical_names,codes) if c==1],
             'previous_month_coverage_available':bool(values[133]),'source_dataset_is_synthetic':True}
    snapshot={'numerical':{n:null(v) for n,v in zip(preprocessor.numerical_names,values)},
              'categorical':dict(zip(preprocessor.categorical_names,target.categories))}
    return CardCandidateInputs(numerical,categorical,observed,support,snapshot)


def score_request(request,runner,*,threshold=.6241546869277954):
    if threshold!=.6241546869277954:raise ValueError('Frozen candidate threshold required')
    features=build_inputs(request,runner.pre)
    probability=float(runner.predict_encoded(features.numerical,features.categorical)[0])
    return {'riskScore':probability,'alert':probability>=threshold,'threshold':threshold,
            'modelVersion':'tabm-calendar-C-v1-epoch9-candidate','modelWeightsSha256':runner.initial_fingerprint,
            'modelInputSha256':hashlib.sha256(features.numerical.tobytes()+features.categorical.tobytes()).hexdigest(),
            'observedContext':features.observed_context,'inputSupport':features.input_support,
            'featureSnapshot':features.feature_snapshot,'featureSchemaVersion':'transaction-history-v2+observed-calendar-v1',
            'deploymentReady':False,'predictionMeaning':'Synthetic-label classification score; not a verified real-fraud probability'}
