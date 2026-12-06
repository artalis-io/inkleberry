#!/usr/bin/env python3
"""Opt-in refill through the real HTTP adapter and public-provider double."""
import concurrent.futures
import json
import unittest
import serving_batch_http as fixed


class RefillHttp(fixed.BatchHttp):
    def setUp(self):
        self.start(IFN_HTTP_TEST_BATCH='1', IFN_HTTP_TEST_REFILL='1')

    def test_refill_metrics_have_one_valid_counter_family(self):
        status, _, body = self.request(path='/metrics')
        self.assertEqual(status, 200)
        text = body.decode()
        family = '# TYPE ifn_serving_refill_admissions_total counter'
        self.assertEqual(text.count(family), 1)
        self.assertNotIn('# TYPE ifn_serving_refill_admissions_total{', text)
        for slot in (0, 1):
            self.assertIn(f'ifn_serving_refill_admissions_total{{slot="{slot}"}} 0', text)

    def test_short_response_retires_while_peer_runs_and_reuses_slot(self):
        for stream in (False, True):
            with self.subTest(stream=stream), concurrent.futures.ThreadPoolExecutor(3) as pool:
                before = self.metrics()['ifn_serving_jobs_retired_total']
                long = pool.submit(self.request, fixed.chat('paced', stream=True, max_tokens=256))
                for text in ('BETA', 'ALPHA', 'BETA'):
                    options = {'stream_options': {'include_usage': True}} if stream else {}
                    status, _, body = pool.submit(
                        self.request, fixed.chat(text, stream=stream, **options)).result(timeout=3)
                    self.assertEqual(status, 200, body)
                    if stream:
                        self.assertEqual(body.count(b'data: [DONE]'), 1)
                        self.assertIn(b'"completion_tokens":3', body)
                    else:
                        data = json.loads(body)
                        self.assertEqual(data['choices'][0]['message']['content'], text * 3)
                        self.assertEqual(data['usage']['completion_tokens'], 3)
                    self.assertFalse(long.done(), 'Refill waited for the original peer')
                    self.assertEqual(self.metrics()['ifn_serving_active_jobs'], 1)
                self.assertEqual(long.result(timeout=3)[0], 200)
                m = self.idle_metrics(before + 4)
                self.assertEqual(m['ifn_serving_refill_enabled'], 1)


class PrefillHttp(RefillHttp):
    def setUp(self):
        self.start(IFN_HTTP_TEST_BATCH='1', IFN_HTTP_TEST_REFILL='1', IFN_HTTP_TEST_PREFILL_SLICES='1')

    def test_prefill_mode_and_counters(self):
        m = self.metrics()
        self.assertEqual(m['ifn_serving_prefill_slices_enabled'], 1)
        status, _, body = self.request(fixed.chat('ALPHA', stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(body.count(b'data: [DONE]'), 1)
        m = self.idle_metrics(1)
        self.assertGreaterEqual(m['ifn_serving_prefill_slices_total{slot="0"}'], 3)

if __name__ == '__main__':
    unittest.main()
