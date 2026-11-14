import math
from collections import defaultdict
import random
import unittest
import numpy as np
from transaction_history_features import (
    TransactionHistory, prepare_event, numerical_names, CARD_CATEGORIES, SOURCE_FIELDS,
)


def bank(day='20230101', hour='0', amount='100', sender='S', recipient='R', institution='A'):
    return {'거래일자':day, '거래시간대':hour, '거래금액':amount,
            '출금계좌일련번호':sender, '입금계좌일련번호':recipient,
            '출금금융회사일련번호':institution, '입금금융회사일련번호':'B',
            '매체구분':'1', '자금구분':'0'}


def card(day='20230101', hour='0', amount='100'):
    return {**{name:'0' for name in CARD_CATEGORIES}, '승인일자':day,
            '승인시간대':hour, '통합승인금액':amount, '카드KEY':'C', '가맹점KEY':'M',
            '카드이용한도금액':'1000', '할부가능개월수':''}


class HistoryTests(unittest.TestCase):
    def test_same_bucket_never_enters_snapshot_for_both_domains(self):
        for domain, make in [('bank',bank), ('card',card)]:
            with self.subTest(domain=domain):
                state=TransactionHistory(domain)
                first,second=prepare_event(domain,make()),prepare_event(domain,make(amount='200'))
                before=state.snapshot(first)
                state.snapshot(second)
                self.assertEqual(before[numerical_names(domain).index('sender_out_all_count_log')],0.)
                state.commit_bucket([first,second])
                with self.assertRaises(ValueError):
                    state.snapshot(first)
                later=state.snapshot(prepare_event(domain,make(hour='3')))
                self.assertAlmostEqual(later[numerical_names(domain).index('sender_out_all_count_log')],math.log1p(2))

    def test_same_day_earlier_bucket_used_and_institution_scoped(self):
        state=TransactionHistory('bank')
        state.commit_bucket([prepare_event('bank',bank())])
        known=state.snapshot(prepare_event('bank',bank(hour='3')))
        other=state.snapshot(prepare_event('bank',bank(hour='3',institution='OTHER')))
        index=numerical_names('bank').index('sender_out_all_count_log')
        self.assertEqual(known[index],math.log1p(1))
        self.assertEqual(other[index],0.)

    def test_reverse_flow_context_uses_past_incoming(self):
        state=TransactionHistory('bank')
        state.commit_bucket([prepare_event('bank',bank(sender='X',recipient='S',institution='X'))])
        row=bank(hour='3',institution='B')
        values=state.snapshot(prepare_event('bank',row))
        self.assertEqual(values[numerical_names('bank').index('sender_in_all_count_log')],math.log1p(1))

    def test_window_boundaries_and_lifetime_preserved(self):
        state=TransactionHistory('bank')
        state.commit_bucket([prepare_event('bank',bank())])
        exact=state.snapshot(prepare_event('bank',bank(day='20230102')))
        after=state.snapshot(prepare_event('bank',bank(day='20230102',hour='3')))
        names=numerical_names('bank')
        self.assertEqual(exact[names.index('sender_out_24h_count_log')],math.log1p(1))
        self.assertEqual(after[names.index('sender_out_24h_count_log')],0.)
        self.assertEqual(after[names.index('sender_out_all_count_log')],math.log1p(1))

    def test_bucket_arrival_permutation_preserves_vectors(self):
        events=[prepare_event('bank',bank(amount=str(a),recipient=str(a%3))) for a in (300,50,900,0)]
        a,b=TransactionHistory('bank'),TransactionHistory('bank')
        a.commit_bucket(events)
        b.commit_bucket(list(reversed(events)))
        row=prepare_event('bank',bank(hour='3'))
        np.testing.assert_allclose(a.snapshot(row),b.snapshot(row),rtol=0,atol=0,equal_nan=True)

    def test_future_query_cannot_destroy_then_reuse_old_window(self):
        state=TransactionHistory('bank')
        state.commit_bucket([prepare_event('bank',bank())])
        state.snapshot(prepare_event('bank',bank(day='20230401')))
        with self.assertRaises(ValueError):
            state.snapshot(prepare_event('bank',bank(day='20230102')))

    def test_label_metadata_and_invalid_values_rejected(self):
        with self.assertRaises(ValueError):
            prepare_event('bank',{**bank(),'이상거래여부':'1'})
        for bad in ({'거래시간대':'1'}, {'거래금액':'nan'}, {'거래금액':True}, {'거래일자':'20230230'}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                prepare_event('bank',{**bank(),**bad})

    def test_mixed_bucket_commit_is_atomic_and_cold_means_missing(self):
        state=TransactionHistory('bank')
        first=prepare_event('bank',bank())
        with self.assertRaises(ValueError):
            state.commit_bucket([first,prepare_event('bank',bank(hour='3'))])
        self.assertIsNone(state.last_tick)
        values=state.snapshot(first)
        self.assertTrue(math.isnan(values[numerical_names('bank').index('sender_out_all_amount_mean_log')]))

    def test_rolling_statistics_match_independent_past_row_oracle(self):
        rng = random.Random(42)
        grouped = defaultdict(list)
        from datetime import date, timedelta
        for _ in range(120):
            day = date(2023,1,1)+timedelta(days=rng.randrange(105))
            row = bank(day=day.strftime('%Y%m%d'), hour=str(rng.randrange(8)*3),
                       amount=str(rng.randrange(10000)), sender=str(rng.randrange(4)), recipient=str(rng.randrange(3)))
            event = prepare_event('bank', row)
            grouped[event.tick].append(event)
        state, past = TransactionHistory('bank'), []
        names = numerical_names('bank')
        for tick, events in sorted(grouped.items()):
            for event in events:
                actual = state.snapshot(event)
                for scope, matching, counterpart in (
                    ('sender_out', [e for e in past if e.sender==event.sender], lambda e:e.recipient),
                    ('recipient_in', [e for e in past if e.recipient==event.recipient], lambda e:e.sender),
                ):
                    party = event.recipient if scope=='sender_out' else event.sender
                    expected = {f'{scope}_all_count_log':math.log1p(len(matching)),
                                f'{scope}_all_distinct_parties_log':math.log1p(len({counterpart(e) for e in matching}))}
                    if matching:
                        expected[f'{scope}_all_gap_hours_log'] = math.log1p(tick-max(e.tick for e in matching))
                    for hours in (24,168,720,2160):
                        window = [e for e in matching if tick-hours <= e.tick < tick]
                        prefix = f'{scope}_{hours}h_'
                        expected.update({prefix+'count_log':math.log1p(len(window)),
                                         prefix+'amount_sum_log':math.log1p(sum(e.amount for e in window)),
                                         prefix+'distinct_parties_log':math.log1p(len({counterpart(e) for e in window})),
                                         prefix+'pair_count_log':math.log1p(sum(counterpart(e)==party for e in window))})
                        if window:
                            expected[prefix+'amount_max_log'] = math.log1p(max(e.amount for e in window))
                    for feature, value in expected.items():
                        self.assertAlmostEqual(actual[names.index(feature)], value, places=12, msg=feature)
            state.commit_bucket(events)
            past.extend(events)


if __name__=='__main__':
    unittest.main()
