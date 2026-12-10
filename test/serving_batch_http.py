#!/usr/bin/env python3
"""Fixed-cohort socket regressions; real HTTP adapter, public-provider CPU double."""
import concurrent.futures
import http.client
import json
import signal
import socket
import time
import unittest
import serving_http as fixture
chat=fixture.chat

class BatchHttp(unittest.TestCase):
    start=fixture.Http.start
    stop=fixture.Http.stop
    tearDown=fixture.Http.tearDown
    request=fixture.Http.request
    metrics=fixture.Http.metrics
    idle_metrics=fixture.Http.idle_metrics
    def setUp(self):self.start(IFN_HTTP_TEST_BATCH='1')
    def test_two_independent_responses_and_usage(self):
        def run(text):return self.request(chat(text))
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            replies=list(pool.map(run,['ALPHA','BETA']))
        for text,(status,headers,body) in zip(['ALPHA','BETA'],replies):
            self.assertEqual(status,200,body)
            self.assertEqual(headers['X-Inkleberry-Execution-Profile'],'grouped-mma-v1')
            data=json.loads(body)
            self.assertEqual(data['choices'][0]['message']['content'],text*3)
            self.assertEqual(data['usage']['completion_tokens'],3)
            self.assertEqual(data['usage']['prompt_tokens'],12)
        m=self.idle_metrics(2)
        self.assertEqual(m['ifn_serving_generated_tokens_total'],6)
        self.assertEqual(m['ifn_serving_throughput_enabled'],1)
    def test_opaque_profile_header_and_independent_streams(self):
        self.stop()
        selected='another-backend-profile-v3'
        self.start(IFN_HTTP_TEST_BATCH='1',IFN_HTTP_TEST_EXECUTION_PROFILE=selected)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            replies=list(pool.map(lambda stream:self.request(chat('ALPHA',stream=stream)),[True,False]))
        for status,headers,body in replies:
            self.assertEqual(status,200,body)
            self.assertEqual(headers['X-Inkleberry-Execution-Profile'],selected)
        self.idle_metrics(2)

    def test_short_response_retires_while_peer_runs_and_reuses_slot(self):
        for stream in (False,True):
            with self.subTest(stream=stream), concurrent.futures.ThreadPoolExecutor(3) as pool:
                before=self.metrics()['ifn_serving_jobs_retired_total']
                long=pool.submit(self.request,chat('paced',stream=True,max_tokens=256))
                short=pool.submit(self.request,chat('BETA',stream=stream,**({'stream_options':{'include_usage':True}} if stream else {})))
                status,_,body=short.result(timeout=3)
                self.assertEqual(status,200,body)
                if stream:
                    self.assertEqual(body.count(b'data: [DONE]'),1)
                    self.assertIn(b'"completion_tokens":3',body)
                else:self.assertEqual(json.loads(body)['usage']['completion_tokens'],3)
                self.assertFalse(long.done(),'Short response waited for the cohort barrier')
                m=self.metrics()
                self.assertEqual(m['ifn_serving_active_jobs'],1)
                # A new queued request can reuse HTTP/native-input job storage;
                # it must wait for the fixed cohort's shared owner to retire.
                queued=pool.submit(self.request,chat('ALPHA'))
                deadline=time.monotonic()+1
                while time.monotonic()<deadline:
                    m=self.metrics()
                    if m['ifn_serving_queued_jobs']==1:break
                    time.sleep(.001)
                self.assertEqual(m['ifn_serving_queued_jobs'],1)
                self.assertFalse(queued.done())
                self.assertEqual(long.result(timeout=3)[0],200)
                status,_,reply=queued.result(timeout=3)
                self.assertEqual(status,200,reply)
                self.assertEqual(json.loads(reply)['choices'][0]['message']['content'],'ALPHA'*3)
                self.idle_metrics(before+3)

    def test_rejection_does_not_poison_peer(self):
        self.assertEqual(self.request(chat('no',temperature=.5))[0],400)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            a=pool.submit(self.request,chat('reject-native'))
            b=pool.submit(self.request,chat('BETA'))
            self.assertEqual(a.result()[0],400)
            self.assertEqual(b.result()[0],200)
        self.assertEqual(self.request(path='/health/ready')[0],200)
        self.idle_metrics(2)
    def test_disconnect_and_solo_recovery(self):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        c.request('POST','/v1/chat/completions',json.dumps(chat('paced',stream=True)),{'Content-Type':'application/json'})
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            peer=pool.submit(self.request,chat('BETA'))
            response=c.getresponse();self.assertEqual(response.status,200)
            response.readline();response.close();c.close()
            self.assertEqual(peer.result()[0],200)
        self.idle_metrics(2)
        status,_,body=self.request(chat('ALPHA'))
        self.assertEqual(status,200,body);self.idle_metrics(3)
    def test_sse_exactly_one_terminal_and_usage(self):
        status,headers,body=self.request(chat('ALPHA',stream=True,stream_options={'include_usage':True}))
        self.assertEqual(status,200,body)
        lines=[s[6:] for s in body.decode().splitlines() if s.startswith('data: ')]
        self.assertEqual(lines.count('[DONE]'),1)
        events=[json.loads(s) for s in lines if s!='[DONE]']
        chunks=[c for e in events for c in e['choices']]
        self.assertEqual(''.join(c.get('delta',{}).get('content','') for c in chunks),'ALPHA'*3)
        self.assertEqual(sum(c.get('finish_reason') is not None for c in chunks),1)
        self.assertEqual([e['usage']['completion_tokens'] for e in events if e.get('usage')],[3])
    def test_stalled_connection_does_not_block_healthy_peer(self):
        slow=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        slow.request('POST','/v1/chat/completions',json.dumps(chat('slow',stream=True)),{'Content-Type':'application/json'})
        before=time.monotonic()
        status,_,body=self.request(chat('BETA'))
        self.assertEqual(status,200,body)
        self.assertLess(time.monotonic()-before,1.0)
        slow.close()
        self.idle_metrics(2)
        self.assertEqual(self.request(path='/health/ready')[0],200)
    def test_shutdown_finishes_both_admitted_members(self):
        # SIGTERM closes admission only: both admitted members of the running
        # cohort still stream to their single terminal and the server exits 0.
        # (The 200-event double needs max_tokens above the 128 default.)
        clients=[]
        for _ in range(2):
            c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
            c.request('POST','/v1/chat/completions',json.dumps(chat('paced',stream=True,max_tokens=256)),{'Content-Type':'application/json'})
            clients.append(c)
        time.sleep(.04)
        self.server.send_signal(signal.SIGTERM)
        for c in clients:
            r=c.getresponse();body=r.read();c.close()
            self.assertEqual(r.status,200,body)
            self.assertEqual(body.count(b'data: [DONE]'),1)
        summary=self.stop()
        self.assertEqual((summary['run'],summary['retire_notifications']),(0,2))
        self.assertEqual(fixture.Http.outcomes(summary),{'completed':2})

if __name__=='__main__':unittest.main()
