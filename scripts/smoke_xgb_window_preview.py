"""Real stored-window XGBoost parity and sealing, on the isolated preview only."""
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from smoke_contextual_api import http_json
from xgb_window_preview import PreviewModel, build_matrix

ROOT=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:8080'
if __name__=='__main__':
    checks=[]
    def check(name, valid):
        if not valid: raise AssertionError(name)
        checks.append(name)
    status,session,_=http_json(BASE,'/api/dashboard/session')
    check('isolated-preview',status==200 and session['ledgerScope']=='isolated_preview' and session['latestXgboostCandidateServed'])
    status,health,_=http_json(BASE,'/api/model-health'); model=PreviewModel()
    check('native-model-connected',status==200 and health['models']['bank_closed_window_xgb_preview']==model.report['model_version'])
    dataset=json.loads((ROOT/'server/src/main/resources/static/bank-replay.json').read_text(encoding='utf-8'))
    last=dataset['items'][-1]['transaction']; query={'date':last['거래일자'],'timeBucket':last['거래시간대']}
    querystring=urlencode(query)
    status,review,raw=http_json(BASE,'/api/bank/closed-window-reviews',query)
    check('real-xgb-review',status in (200,201) and review['algorithm']=='XGBoost' and review['inputFeatureCount']==142)
    status,lookup,lookup_raw=http_json(BASE,'/api/bank/closed-window-reviews?'+querystring)
    check('saved-review-equals-response',status==200 and lookup_raw==raw)
    status,replay,replay_raw=http_json(BASE,'/api/bank/closed-window-reviews',query)
    check('immutable-review-retry',status==200 and replay_raw==raw)
    events=[];snapshots=[]
    for item in review['items']:
        status,evidence,_=http_json(BASE,'/api/bank/contextual-v2-decisions/'+item['decisionId'])
        check('review-links-'+item['decisionId'],status==200)
        events.append({**last,'거래금액':evidence['decision']['amount']})
        snapshots.append(evidence['featureSnapshot'])
    history=[item['transaction'] for item in dataset['items'] if (item['transaction']['거래일자'],item['transaction']['거래시간대'])<(query['date'],query['timeBucket'])]
    matrix,_=build_matrix(events,snapshots,history,model.report)
    independent=model.model.inplace_predict(matrix)
    check('all-native-scores-match',all(math.isclose(float(score),item['riskScore'],abs_tol=1e-7,rel_tol=0) for score,item in zip(independent,review['items'])))
    check('fixed-training-policy',review['threshold']==model.report['threshold_policy']['threshold'] and all(item['alert']==(item['riskScore']>=review['threshold']) for item in review['items']))
    check('all-local-prior-rows-used',review['priorLedgerRows']==len(history))
    invalid={**query,'events':events,'labels':[1]};status,_,_=http_json(BASE,'/api/bank/closed-window-reviews',invalid)
    check('client-cannot-supply-labels-or-events',status==400)
    altered={**last,'거래금액':int(last['거래금액'])+1};status,_,_=http_json(BASE,'/api/bank/contextual-v2-events',altered,'xgb-preview-sealed-check')
    check('sealed-window-rejects-new-transaction',status==409)
    status,unchanged,unchanged_raw=http_json(BASE,'/api/bank/closed-window-reviews?'+querystring)
    check('failed-write-preserves-review',status==200 and unchanged_raw==raw)
    result={'checksPassed':len(checks),'checks':checks,'modelVersion':review['modelVersion'],'features':142,'newFits':0,
        'priorLedgerRows':len(history),'observedRows':review['observedRows'],'items':review['items'],'releaseReady':False}
    (ROOT/'data/work-state/stage30-2-runtime-validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','items')}))
