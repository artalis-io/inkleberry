#!/usr/bin/env python3
"""Real HTTP/1.1 sockets against the replaceable Keel adapter and CPU ABI double."""
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import select
import random
import signal
import socket
import struct
import subprocess
import sys
import time
import unittest

PROGRAM = str(Path(sys.argv.pop(1)).resolve())


def chat(content='hello', **options):
    return dict(model='inkling-mini', messages=[dict(role='user', content=content)], **options)


class Http(unittest.TestCase):
    def setUp(self):
        self.start()

    def start(self, **environment):
        self.server = subprocess.Popen([PROGRAM], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ, **environment))
        self.assertTrue(select.select([self.server.stdout], [], [], 10)[0], 'No listen event')
        line = self.server.stdout.readline()
        self.assertTrue(line.strip().isdigit(), line)
        self.port = int(line)

    def stop(self, code=0):
        if self.server.poll() is None:
            self.server.send_signal(signal.SIGTERM)
        try:
            out, err = self.server.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            self.server.kill()
            out, err = self.server.communicate()
            self.fail('HTTP shutdown did not finish: ' + err[-2000:])
        self.assertEqual(self.server.returncode, code, err[-4000:])
        summaries = [json.loads(line) for line in out.splitlines() if line.startswith('{')]
        return summaries[-1] if summaries else {}

    def exited(self):
        """The server left its loop by itself: an unusable session, which makes
        inkleberry-serve exit 1 so that its supervisor replaces it."""
        self.server.wait(timeout=10)
        summary = self.stop(code=1)
        self.assertTrue(summary['unusable'], summary)
        self.assertNotEqual(summary['run'], 0)
        events = [o['event'] for o in summary['observations']]
        self.assertEqual(events.count('admitted'), events.count('finished'))
        return summary

    @staticmethod
    def outcomes(summary):
        counts = {}
        for o in summary['observations']:
            if o['event'] == 'finished':
                counts[o['outcome']] = counts.get(o['outcome'], 0) + 1
        return counts

    def wait_until(self, condition, what, timeout=5):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, what)
            time.sleep(.01)

    def health(self, path):
        status, _, body = self.request(path=path)
        return status, json.loads(body)

    def running(self, content):
        """Start a collected request and wait until the provider runs it."""
        pool = concurrent.futures.ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        future = pool.submit(self.request, chat(content))
        self.assertTrue(select.select([self.server.stdout], [], [], 5)[0])
        self.assertEqual(self.server.stdout.readline().strip(), 'RUN')
        return future

    def tearDown(self):
        if self.server.stdout and not self.server.stdout.closed:
            self.stop()

    def request(self, value=None, path='/v1/chat/completions', content_type='application/json', headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        body = json.dumps(value, ensure_ascii=False).encode() if isinstance(value, dict) else value
        actual_headers = dict(headers or {})
        if value is not None: actual_headers['Content-Type'] = content_type
        connection.request('GET' if value is None else 'POST', path, body, actual_headers)
        response = connection.getresponse()
        status, headers, data = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return status, headers, data

    def metrics(self):
        status, headers, body = self.request(path='/metrics')
        self.assertEqual(status, 200, body)
        self.assertTrue(headers['Content-Type'].startswith('text/plain; version=0.0.4'))
        return {line.rsplit(' ', 1)[0]: float(line.rsplit(' ', 1)[1])
                for line in body.decode().splitlines() if line and not line.startswith('#')}

    def idle_metrics(self, retired):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            values = self.metrics()
            if values['ifn_serving_jobs_retired_total'] == retired and not values['ifn_serving_retained_jobs'] and not values['ifn_http_retained_responses']:
                return values
            time.sleep(.005)
        self.fail('Jobs did not retire: ' + repr(values))

    def test_model_sampling_ceiling(self):
        headers = {'x-api-key': 'test-key', 'anthropic-version': '2023-06-01'}
        for mode, limit in [(None, 200058), ('IFN_HTTP_TEST_LARGE_VOCAB', 262148),
                            ('IFN_HTTP_TEST_LEGACY_SIZE', 200058)]:
            if mode:
                self.stop()
                self.start(**{mode: '1'})
            for k, expected in [(0, 200), (limit, 200), (limit + 1, 400),
                                (2**32, 400), (-1, 400)]:
                status, _, body = self.request(chat(max_tokens=32, top_k=k),
                                               '/v1/messages', headers=headers)
                self.assertEqual(status, expected, (mode, k, body))
            self.assertEqual(self.metrics()['ifn_serving_jobs_admitted_total'], 2)
            self.assertEqual(self.request(chat(top_k=1))[0], 400)

    def test_anthropic_messages_and_stream(self):
        headers = {'x-api-key': 'test-key', 'anthropic-version': '2023-06-01'}
        body = chat([dict(type='text', text='hel'), dict(type='text', text='lo')])
        count_status, _, count = self.request(body, '/v1/messages/count_tokens', headers=headers)
        self.assertEqual(count_status, 200, count)
        self.assertEqual(json.loads(count), {'input_tokens': 11})
        self.assertEqual(self.metrics()['ifn_serving_jobs_admitted_total'], 0)
        body['max_tokens'] = 128
        status, wire_headers, raw = self.request(body, '/v1/messages', headers=headers)
        self.assertEqual(status, 200, raw)
        self.assertIn('request-id', {key.lower() for key in wire_headers})
        message = json.loads(raw)
        self.assertTrue(message['id'].startswith('msg-'))
        self.assertEqual(message['type'], 'message')
        self.assertEqual(message['role'], 'assistant')
        self.assertEqual(message['stop_reason'], 'end_turn')
        self.assertEqual(message['usage'], {'input_tokens': 12, 'output_tokens': 3})

        status, wire_headers, raw = self.request(dict(body, stream=True), '/v1/messages',
                                                  headers=headers)
        self.assertEqual(status, 200, raw)
        events = []
        for record in raw.decode().strip().split('\n\n'):
            event, data = record.split('\n', 1)
            event = event.removeprefix('event: ')
            value = json.loads(data.removeprefix('data: '))
            self.assertEqual(event, value['type'])
            events.append(value)
        self.assertEqual([x['type'] for x in events[:2]], ['message_start', 'content_block_start'])
        self.assertEqual([x['type'] for x in events[-3:]],
                         ['content_block_stop', 'message_delta', 'message_stop'])
        self.assertEqual(events[0]['message']['usage']['input_tokens'], 11)
        self.assertEqual(events[-2]['usage']['output_tokens'], 3)
        text = ''.join(x['delta']['text'] for x in events if x['type'] == 'content_block_delta')
        self.assertEqual(message['content'], [{'type': 'text', 'text': text}])
        self.assertEqual(self.request(chat())[0], 200)

    def test_anthropic_tools_and_results(self):
        headers = {'x-api-key': 'test-key', 'anthropic-version': '2023-06-01'}
        body = chat('calculate', max_tokens=128, tools=[
            dict(name='calculator', input_schema=dict(type='object',
                properties=dict(expression=dict(type='string'))))])
        status, _, raw = self.request(body, '/v1/messages', headers=headers)
        self.assertEqual(status, 200, raw)
        result = json.loads(raw)
        self.assertEqual(result['stop_reason'], 'tool_use')
        tool = next(block for block in result['content'] if block['type'] == 'tool_use')
        self.assertEqual(tool['input'], {'expression': '2+2'})
        followup = dict(body, messages=body['messages'] + [
            dict(role='assistant', content=result['content']),
            dict(role='user', content=[dict(type='tool_result', tool_use_id=tool['id'], content='4')])])
        status, _, raw = self.request(followup, '/v1/messages', headers=headers)
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)['content'], [{'type': 'text', 'text': 'The result is 4.'}])
        followup['messages'][-1]['content'][0]['tool_use_id'] = 'mismatched-id'
        self.assertEqual(self.request(followup, '/v1/messages', headers=headers)[0], 400)

        body['messages'][0]['content'] = 'two-calls'
        status, _, raw = self.request(dict(body, stream=True), '/v1/messages', headers=headers)
        self.assertEqual(status, 200, raw)
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith('data: ')]
        calls = {}
        for event in events:
            if event['type'] == 'content_block_start' and event['content_block']['type'] == 'tool_use':
                calls[event['index']] = ['', event['content_block']['id']]
            if event['type'] == 'content_block_delta' and event['delta']['type'] == 'input_json_delta':
                calls[event['index']][0] += event['delta']['partial_json']
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({record[1] for record in calls.values()}), 2)
        self.assertTrue(all(isinstance(json.loads(record[0]), dict) for record in calls.values()))
        self.assertEqual(events[-2]['delta']['stop_reason'], 'tool_use')
        self.assertEqual(events[-1]['type'], 'message_stop')

    def test_anthropic_validation(self):
        headers = {'x-api-key': 'test-key', 'anthropic-version': '2023-06-01'}
        body = chat(max_tokens=32)
        for payload, request_headers, expected in [
            (body, dict(headers, **{'x-api-key': 'wrong-key'}), 401),
            (body, dict(headers, Authorization='Bearer test-key'), 401),
            (body, dict(headers, **{'anthropic-version': '1999-01-01'}), 400),
            (chat(), headers, 400),
            (dict(body, tools=[]), headers, 400),
        ]:
            with self.subTest(expected=expected, payload=payload):
                status, _, raw = self.request(payload, '/v1/messages', headers=request_headers)
                self.assertEqual(status, expected, raw)
                self.assertEqual(json.loads(raw)['type'], 'error')
                self.assertNotIn(b'wrong-key', raw)
        modern = dict(headers, **{'anthropic-version': '2026-10-21'})
        self.assertEqual(self.request(body, '/v1/messages', headers=modern)[0], 200)
        for option in ({'temperature': 0}, {'top_p': 1}, {'top_k': 1}):
            self.assertEqual(self.request(dict(body, **option), '/v1/messages', headers=modern)[0], 400)
            self.assertEqual(self.request(dict(body, **option), '/v1/messages', headers=headers)[0], 200)
        count = chat(system=[dict(type='text', text='rules')])
        status, _, raw = self.request(count, '/v1/messages/count_tokens', headers=headers)
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw), {'input_tokens': 19})

    def test_tokenize_gateway_contract(self):
        auth = {'Authorization': 'Bearer test-key'}
        status, _, body = self.request(chat(), path='/tokenize', headers={'Authorization': 'Bearer wrong-key'})
        self.assertEqual(status, 401)
        status, _, body = self.request(dict(chat(), add_generation_prompt=True), path='/tokenize', headers=auth)
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body), dict(count=11, max_model_len=8192))
        # Counting is independent of request admission and output reservations.
        status, _, body = self.request(dict(model='inkling-mini', prompt='x' * 9000), path='/tokenize', headers=auth)
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)['count'], 9000)
        values = self.metrics()
        self.assertEqual(values['ifn_serving_jobs_admitted_total'], 0)
        status, _, body = self.request(path='/health')
        self.assertEqual(status, 200, body)

    def test_tokenize_rejects_unsupported_or_ambiguous_inputs(self):
        auth = {'Authorization': 'Bearer test-key'}
        for extra in [dict(add_generation_prompt=False), dict(continue_final_message=True),
                      dict(chat_template='custom'), dict(chat_template_kwargs={}),
                      dict(add_special_tokens=True), dict(max_tokens=10)]:
            status, _, body = self.request(dict(chat(), **extra), path='/tokenize', headers=auth)
            self.assertEqual(status, 400, (extra, body))
        duplicate = '{"model":"inkling-mini","model":"inkling-mini","messages":[{"role":"user","content":"hello"}]}'
        self.assertEqual(self.request(duplicate, path='/tokenize', headers=auth)[0], 400)
        self.stop(); self.start(IFN_HTTP_TEST_NO_TOKENIZER='1')
        self.assertEqual(self.request(chat(), path='/tokenize', headers=auth)[0], 503)

    def test_tokenize_tools_and_active_generation(self):
        auth = {'Authorization': 'Bearer test-key'}
        for choice in ('auto', 'none'):
            request = self.tool_chat(tool_choice=choice)
            status, _, body = self.request(request, path='/tokenize', headers=auth)
            self.assertEqual(status, 200, body)
            self.assertGreater(json.loads(body)['count'], 0)
        client = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        try:
            client.request('POST', '/v1/chat/completions', json.dumps(chat('paced', stream=True)), auth | {'Content-Type': 'application/json'})
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertTrue(response.readline().startswith(b'data: '))
            for _ in range(10):
                self.assertEqual(self.request(chat(), path='/tokenize', headers=auth)[0], 200)
            body = response.read()
            self.assertTrue(body.endswith(b'data: [DONE]\n\n'), body)
        finally:
            client.close()

    def test_public_client_example(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('ifn_public_client', Path(__file__).resolve().parents[1] / 'examples/http/client.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        client = module.Client(f'http://127.0.0.1:{self.port}', 'test-key')
        messages = chat()['messages']
        self.assertEqual(client.tokenize(messages)['count'], 11)
        events = list(client.stream(messages))
        self.assertTrue(any(event.get('usage') for event in events))
        interrupted = client.stream(chat('paced')['messages'])
        next(interrupted); interrupted.close()
        # A new request remains independent of the abandoned stream.
        self.assertTrue(list(client.stream(messages)))

    def test_equal_deadline_timers_preserve_expiry_cause(self):
        self.stop();self.start(IFN_HTTP_TEST_EQUAL_DEADLINES='1')
        for attempt in range(100):
            client=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
            try:
                client.request('POST','/v1/chat/completions',json.dumps(chat('paced',stream=True)),
                    {'Content-Type':'application/json','Authorization':'Bearer test-key'})
                response=client.getresponse()
                try:
                    wire=response.read().decode()
                except http.client.IncompleteRead as error:
                    wire=error.partial.decode()
                self.assertNotIn('[DONE]',wire)
            except http.client.RemoteDisconnected:
                pass  # The outer safety cutoff can close before error headers.
            finally:
                client.close()
            limit=time.monotonic()+5
            while True:
                status,_,data=self.request(path='/metrics',headers={'Authorization':'Bearer test-key'})
                self.assertEqual(status,200)
                metrics={line.split()[0]:float(line.split()[1]) for line in data.decode().splitlines()
                         if line and not line.startswith('#')}
                if (metrics['ifn_serving_jobs_retired_total']==attempt+1 and
                        metrics['ifn_http_retained_responses']==0):break
                self.assertLess(time.monotonic(),limit,'Expired job did not retire')
                time.sleep(.002)
            self.assertEqual(metrics['ifn_serving_jobs_total{outcome="deadline"}'],attempt+1)
            self.assertEqual(metrics['ifn_serving_jobs_total{outcome="cancelled"}'],0)
        records=[r for r in self.stop()['observations'] if r['event']=='finished']
        self.assertEqual(len(records),100)
        self.assertTrue(all(r['native_reason']==2 and r['outcome']=='deadline' and
                            r['cleanup_complete'] and not r['close_status'] for r in records))

    def test_completion_ids_are_namespaced_and_stable_in_every_response_form(self):
        identities=set()
        for namespace in ('A'*32, 'B'*32):
            self.stop();self.start(IFN_HTTP_TEST_NAMESPACE=namespace)
            for tools in (False, True):
                for stream in (False, True):
                    body=self.tool_chat() if tools else chat()
                    body['stream']=stream
                    if stream:body['stream_options']=dict(include_usage=True)
                    status,headers,wire=self.request(body)
                    self.assertEqual(status,200,wire)
                    self.assertTrue(headers['X-Request-ID'].startswith('req-'+namespace+'-'))
                    if stream:
                        frames=[json.loads(line[6:]) for line in wire.decode().splitlines() if line.startswith('data: {')]
                        ids={f['id'] for f in frames}
                        self.assertEqual(len(ids),1)
                        self.assertEqual(wire.count(b'data: [DONE]'),1)
                        self.assertTrue(any(f.get('usage') for f in frames))
                        self.assertTrue(any(c.get('finish_reason') for f in frames for c in f['choices']))
                        if tools:self.assertTrue(any('tool_calls' in c.get('delta',{}) for f in frames for c in f['choices']))
                        identity=ids.pop()
                    else:identity=json.loads(wire)['id']
                    self.assertTrue(identity.startswith('chatcmpl-'+namespace+'-'),identity)
                    self.assertNotIn(identity,identities)
                    identities.add(identity)
        self.assertEqual(len(identities),8)

    def test_prefix_reuse_uses_verified_principals_and_rejects_client_scopes(self):
        self.stop();self.start(IFN_HTTP_TEST_PREFIX_CACHE='1')
        def snapshot():
            status,_,data=self.request(path='/metrics',headers={'Authorization':'Bearer test-key'})
            self.assertEqual(status,200)
            return {line.rsplit(' ',1)[0]:float(line.rsplit(' ',1)[1]) for line in data.decode().splitlines() if line and not line.startswith('#')}
        def idle():
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                m=snapshot()
                if not m['ifn_serving_retained_jobs'] and not m['ifn_http_retained_responses']:return m
                time.sleep(.005)
            self.fail('Prefix job failed to retire')
        self.assertEqual(self.request(chat())[0],401)
        self.assertEqual(snapshot()['ifn_serving_prefix_cache_enabled'],1)
        total=0
        for key,hit in [('test-key',False),('test-key',True),('other-key',False),('other-key',True),('test-key',False)]:
            status,_,_=self.request(chat(),headers={'Authorization':'Bearer '+key,'X-Cache-Scope':'other'})
            self.assertEqual(status,200);total+=4 if hit else 0
            self.assertEqual(idle()['ifn_serving_prefix_reused_tokens_total'],total)
        self.assertEqual(self.request(chat(cache_scope='other'),headers={'Authorization':'Bearer test-key'})[0],400)
        self.assertEqual(idle()['ifn_serving_prefix_reused_tokens_total'],total)
        for _ in range(5):self.assertEqual(self.server.stdout.readline().strip(),'RUN')
        client=socket.create_connection(('127.0.0.1',self.port),timeout=5)
        data=json.dumps(chat('delay:1500',stream=True)).encode()
        client.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-key\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n'.encode()+data)
        self.assertTrue(select.select([self.server.stdout],[],[],5)[0])
        self.assertEqual(self.server.stdout.readline().strip(),'RUN')
        self.assertEqual(snapshot()['ifn_serving_active_jobs'],1)
        client.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0));client.close()
        idle();before=snapshot()['ifn_serving_prefix_reused_tokens_total']
        self.assertEqual(self.request(chat(),headers={'Authorization':'Bearer test-key'})[0],200)
        self.assertEqual(idle()['ifn_serving_prefix_reused_tokens_total'],before)
        self.assertEqual(self.request(chat(),headers={'Authorization':'Bearer test-key'})[0],200)
        self.assertEqual(idle()['ifn_serving_prefix_reused_tokens_total'],before+4)

    def test_request_observations_correlate_success_errors_and_exclude_payloads(self):
        expected={}
        for content in ['private-prompt-marker','limit-text','limit-call','malformed-call']:
            status,headers,_=self.request(self.tool_chat(content),headers={'X-Request-ID':'private-client-marker'})
            request_id=headers['X-Request-ID'];self.assertRegex(request_id,r'^req-test-process-[0-9]+$')
            self.assertNotIn(request_id,expected);expected[request_id]=status
        status,headers,_=self.request(chat('private-auth-body'),headers={'Authorization':'Bearer private-credential'})
        self.assertEqual(status,401);expected[headers['X-Request-ID']]=status
        summary=self.stop();records=summary['observations']
        self.assertEqual(summary['retire_notifications'],sum(r['event']=='finished' for r in records))
        terminal=[r for r in records if r['event'] in ['finished','rejected']]
        self.assertEqual(len(terminal),len(expected))
        self.assertEqual({r['request_id']:r['http_status'] for r in terminal},expected)
        self.assertEqual(len({r['request_id'] for r in terminal}),len(expected))
        outcomes={r['outcome'] for r in terminal}
        self.assertTrue({'completed','output_limit','incomplete_generation','failed','rejected'}<=outcomes)
        for r in records:
            self.assertEqual(r['build_id'],'test-build');self.assertEqual(r['model_id'],'test-model')
            self.assertEqual(r['schema_version'],1)
            self.assertEqual(set(r),{'schema_version','type','event','request_id','build_id','model_id',
                'outcome','error_code','http_status','response_complete','native_called','cleanup_complete',
                'native_reason','native_status','close_status','native_finish','elapsed_ns','queue_ns',
                'first_output_ns','first_response_ns','run_ns','input_tokens','output_tokens'})
            if r['event']=='finished':self.assertTrue(r['cleanup_complete'])
        serialized=json.dumps(records)
        for private in ['private-prompt-marker','private-client-marker','private-auth-body','private-credential','expression','calculator']:
            self.assertNotIn(private,serialized)

    def test_context_limits_reject_without_execution_and_recover(self):
        self.stop()
        self.server=subprocess.Popen([PROGRAM],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
            env=dict(os.environ,IFN_HTTP_TEST_CONTEXT_LIMIT='1'))
        self.assertTrue(select.select([self.server.stdout],[],[],10)[0])
        self.port=int(self.server.stdout.readline())
        before=self.idle_metrics(0)
        rejected=[]
        for stream in [False,True]:
            for option in ['max_tokens','max_completion_tokens']:
                for content,limit in [('x'*8160,27),('hello',8192),('hello',2**64-1),('é'*4090,32)]:
                    status,headers,raw=self.request(chat(content,stream=stream,**{option:limit}))
                    self.assertEqual(status,400,raw)
                    self.assertNotIn('Retry-After',headers)
                    self.assertEqual(json.loads(raw)['error']['code'],'context_length_exceeded')
                    self.assertIn('Reduce messages',json.loads(raw)['error']['message'])
                    rejected.append(headers['X-Request-ID'])
        for stream in [False,True]:
            status,headers,raw=self.request(self.tool_chat('x'*9000,stream=stream))
            self.assertEqual(status,400,raw)
            self.assertEqual(json.loads(raw)['error']['code'],'context_length_exceeded')
            rejected.append(headers['X-Request-ID'])
        after=self.idle_metrics(len(rejected))
        self.assertEqual(after['ifn_serving_run_seconds_count'],before['ifn_serving_run_seconds_count'])
        self.assertEqual(after['ifn_serving_generated_tokens_total'],before['ifn_serving_generated_tokens_total'])
        self.assertEqual(after['ifn_serving_input_tokens_total'],before['ifn_serving_input_tokens_total'])
        self.assertEqual(after['ifn_http_context_limits_total'],len(rejected))
        self.assertEqual(self.request(chat('hello'))[0],200)
        records=self.stop()['observations']
        final=[r for r in records if r['event']=='finished' and r['request_id'] in rejected]
        self.assertEqual(len(final),len(rejected))
        for r in final:
            self.assertEqual(r['outcome'],'rejected');self.assertFalse(r['native_called'])
            self.assertTrue(r['cleanup_complete']);self.assertIsNone(r['run_ns'])

    def test_queued_deadline_observation_has_no_invented_native_usage(self):
        primary=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        primary.request('POST','/v1/chat/completions',json.dumps(chat('delay:1000')),{'Content-Type':'application/json'})
        self.assertTrue(select.select([self.server.stdout],[],[],5)[0])
        self.assertEqual(self.server.stdout.readline().strip(),'RUN')
        status,headers,raw=self.request(chat())
        self.assertEqual(status,504,raw);request_id=headers['X-Request-ID']
        response=primary.getresponse();self.assertEqual(response.status,200);response.read();primary.close()
        self.idle_metrics(2)
        self.assertEqual(self.request(chat())[0],200)
        records=self.stop()['observations']
        final=[r for r in records if r['event']=='finished' and r['request_id']==request_id]
        self.assertEqual(len(final),1);record=final[0]
        self.assertEqual(record['outcome'],'deadline');self.assertFalse(record['native_called'])
        self.assertIsNone(record['run_ns']);self.assertIsNone(record['input_tokens'])
        self.assertIsNone(record['output_tokens']);self.assertGreaterEqual(record['queue_ns'],400000000)

    def test_observer_failure_cannot_change_requests(self):
        self.stop()
        self.server=subprocess.Popen([PROGRAM],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
            env=dict(os.environ,IFN_HTTP_TEST_DROP_OBSERVATIONS='1'))
        self.port=int(self.server.stdout.readline())
        for _ in range(3):self.assertEqual(self.request(chat())[0],200)
        values=self.idle_metrics(3)
        self.assertEqual(values['ifn_http_observation_dropped_total'],6)
        self.assertEqual(self.stop()['observations'],[])

    def test_concurrent_request_ids_and_late_cancel_observations(self):
        def submit(i):
            status,headers,_=self.request(chat('paced' if i==0 else 'hello',stream=bool(i%2)))
            return status,headers['X-Request-ID']
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(submit,range(4)))
        self.assertEqual(len({r[1] for r in results}),4)
        # Response completion precedes physical retirement; observe free capacity
        # before this independent disconnect probe instead of assuming timing.
        self.idle_metrics(self.metrics()['ifn_serving_jobs_admitted_total'])
        # A disconnected request must still produce one final native retirement record.
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        c.request('POST','/v1/chat/completions',json.dumps(chat('paced',stream=True)),{'Content-Type':'application/json'})
        response=c.getresponse();request_id=response.getheader('X-Request-ID')
        self.assertEqual(response.status,200);self.assertTrue(response.readline().startswith(b'data: '))
        admitted=self.metrics()['ifn_serving_jobs_admitted_total']
        c.sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0))
        response.close();c.close()
        self.idle_metrics(admitted)
        self.assertEqual(self.request(chat())[0],200)
        records=self.stop()['observations']
        final=[r for r in records if r['event']=='finished' and r['request_id']==request_id]
        self.assertEqual(len(final),1);self.assertTrue(final[0]['cleanup_complete'])
        self.assertFalse(final[0]['response_complete'])
        self.assertIn(final[0]['outcome'],['cancelled','disconnected'])
        for r in records:
            if r['event']=='finished' and r['native_called'] and r['native_status']==0:
                self.assertEqual(r['input_tokens'],12);self.assertIsInstance(r['output_tokens'],int)
                self.assertGreaterEqual(r['elapsed_ns'],r['queue_ns'])

    def test_metrics_accounting_privacy_and_authorization(self):
        initial = self.metrics()
        self.assertEqual(initial['ifn_serving_ready'], 1)
        self.assertEqual(initial['ifn_serving_jobs_admitted_total'], 0)
        self.assertEqual(self.request(path='/metrics', headers={'Authorization':'Bearer private-secret'})[0], 401)
        self.assertEqual(self.request(chat('private-marker'))[0], 200)
        values = self.idle_metrics(1)
        self.assertEqual(values['ifn_serving_jobs_admitted_total'], 1)
        self.assertEqual(values['ifn_serving_jobs_total{outcome="ok"}'], 1)
        self.assertEqual(values['ifn_serving_input_tokens_total'], 12)
        self.assertEqual(values['ifn_serving_generated_tokens_total'], 3)
        self.assertEqual(values['ifn_serving_run_seconds_count'], 1)
        self.assertEqual(values['ifn_serving_first_output_seconds_count'], 1)
        self.assertEqual(values['ifn_http_errors_total{status="401"}'], 1)
        self.assertEqual(values['ifn_serving_decode_tokens_total'], 0, 'No provider timing -> no invented decode rate')
        for histogram in ['queue_wait', 'first_output', 'run']:
            prefix = 'ifn_serving_' + histogram + '_seconds'
            buckets = [values[key] for key in values if key.startswith(prefix + '_bucket')]
            self.assertEqual(buckets, sorted(buckets))
            self.assertEqual(values[prefix + '_bucket{le="+Inf"}'], values[prefix + '_count'])
        body = self.request(path='/metrics')[2]
        for private in [b'private-marker', b'private-secret', b'loopback', b'inkling-mini', b'chatcmpl']:
            self.assertNotIn(private, body)
        self.assertEqual(self.metrics()['ifn_serving_jobs_retired_total'], 1)

    def test_metrics_cancelled_native_work_survives_transport_retirement(self):
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        data = json.dumps(chat('delay:1500', stream=True)).encode()
        client.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n'.encode()+data)
        self.assertTrue(select.select([self.server.stdout], [], [], 5)[0])
        self.assertEqual(self.server.stdout.readline().strip(), 'RUN')
        self.assertEqual(self.metrics()['ifn_serving_active_jobs'], 1)
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        client.close()
        self.idle_metrics(1)
        self.assertEqual(self.request(chat())[0], 200)
        values = self.idle_metrics(2)
        self.assertEqual(values['ifn_serving_jobs_total{outcome="cancelled"}'], 1)
        self.assertEqual(values['ifn_serving_jobs_total{outcome="ok"}'], 1)
        self.assertEqual(values['ifn_http_disconnect_retirements_total'], 1)
        self.assertGreater(values['ifn_http_disconnect_retirement_nanoseconds_total'], 0)
        self.assertEqual(values['ifn_http_chat_responses_aborted_total'], 1)
        self.assertEqual(values['ifn_serving_run_seconds_count'], 2)

    def disconnect_while_running(self, content):
        """Start a run, wait for it, then reset the client. The double takes
        300 ms to unwind the cancellation (the rest of a step)."""
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        data = json.dumps(chat(content, stream=True)).encode()
        client.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n'.encode()+data)
        self.assertTrue(select.select([self.server.stdout], [], [], 5)[0])
        self.assertEqual(self.server.stdout.readline().strip(), 'RUN')
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        client.close()
        time.sleep(.05)  # the loop sees the reset and cancels; the run is still unwinding

    def test_admitted_while_cancellation_unwinds(self):
        self.disconnect_while_running('unwind')
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            queued = pool.submit(self.request, chat())
            for _ in range(10):  # readiness holds while the cancelled run unwinds
                status, _, body = self.request(path='/health/ready')
                self.assertEqual((status, json.loads(body)), (200, {'status': 'ready'}))
                time.sleep(.01)
            self.assertEqual(self.metrics()['ifn_serving_ready'], 1)
            status, _, body = queued.result()
        self.assertEqual(status, 200, body)
        values = self.idle_metrics(2)
        self.assertEqual(values['ifn_serving_jobs_total{outcome="cancelled"}'], 1)
        self.assertEqual(values['ifn_serving_jobs_total{outcome="ok"}'], 1)
        self.assertEqual(self.request(path='/health/ready')[0], 200)

    def test_cancellation_that_poisons_the_session_fails_queued_work_and_exits(self):
        self.disconnect_while_running('unwind-fail')
        status, _, body = self.request(chat())
        # Admitted behind the cancellation, then failed when it left the
        # session unusable, not refused at admission.
        self.assertEqual(status, 503, body)
        self.assertIn(b'Generation failed', body)
        # Every response is retired; then the server leaves by itself, so a
        # supervisor replaces it instead of it staying up unready.
        summary = self.exited()
        self.assertEqual(self.outcomes(summary), {'cancelled': 1, 'backend_failure': 1})

    def test_models_health_and_collected_unicode(self):
        for path in ['/health/live', '/health/ready', '/v1/models']:
            status, _, body = self.request(path=path)
            self.assertEqual(status, 200)
            self.assertIsInstance(json.loads(body), dict)
        status, _, body = self.request(chat())
        self.assertEqual(status, 200, body)
        plan = json.loads(body)
        self.assertEqual(plan['choices'][0]['message'], dict(role='assistant', content='éé', reasoning_content='é'))
        self.assertEqual(plan['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(plan['usage'], dict(prompt_tokens=12, completion_tokens=3, total_tokens=15))
        self.assertGreater(plan['created'], 0)

    def test_sse_order_usage_and_exactly_one_finish(self):
        status, headers, body = self.request(chat(stream=True, stream_options=dict(include_usage=True)))
        self.assertEqual(status, 200, body)
        self.assertEqual(headers['Content-Type'], 'text/event-stream')
        events = [line[6:] for line in body.decode().splitlines() if line.startswith('data: ')]
        self.assertEqual(events[-1], '[DONE]')
        self.assertEqual(events.count('[DONE]'), 1)
        chunks = [json.loads(line) for line in events[:-1]]
        self.assertEqual(len({c['id'] for c in chunks}), 1)
        self.assertEqual(len({c['created'] for c in chunks}), 1)
        choices = [c['choices'][0] for c in chunks if c['choices']]
        self.assertEqual(choices[0]['delta']['role'], 'assistant')
        self.assertEqual(''.join(c['delta'].get('content', '') for c in choices), 'éé')
        self.assertEqual(''.join(c['delta'].get('reasoning_content', '') for c in choices), 'é')
        self.assertEqual([c['finish_reason'] for c in choices if c['finish_reason']], ['stop'])
        self.assertEqual(chunks[-1]['usage']['total_tokens'], 15)

    def test_invalid_and_unsupported_requests(self):
        cases = [b'{', b'{"model":"inkling-mini","model":"inkling-mini","messages":[{"role":"user","content":"x"}]}',
                 chat(tools=[]), chat(n=2), chat(seed=-1), chat(temperature=float('nan')),
                 chat(max_tokens=8, max_completion_tokens=9), chat(stop=[]),
                 dict(model='unknown', messages=[dict(role='user', content='x')]),
                 dict(model='inkling-mini', messages=[dict(role='tool', content='x')]),
                 dict(model='inkling-mini', messages=[dict(role='user', content=[dict(type='text', text='x')])]),
                 dict(model='inkling-mini', messages=[dict(role='user', content='x', unknown=1)])]
        for value in cases:
            with self.subTest(value=value):
                status, _, body = self.request(value)
                self.assertEqual(status, 400, body)
                self.assertIn('error', json.loads(body))
        status, _, _ = self.request(chat(), content_type='application/x-www-form-urlencoded')
        self.assertEqual(status, 415)

    def test_seeded_malformed_protocol_inputs_recover(self):
        rng = random.Random(5071)
        cases = [bytes(rng.randrange(256) for _ in range(rng.randrange(1024))) for _ in range(64)]
        cases += [b'[' * 1024 + b'0' + b']' * 1024,
                  b'{"model":"inkling-mini","messages":[{"role":"user","content":"\\u0000"}]}']
        for index, value in enumerate(cases):
            with self.subTest(seed=5071, case=index):
                status, _, body = self.request(value)
                self.assertEqual(status, 400, body)
        self.assertEqual(self.request(chat())[0], 200)

    def test_native_validation_precedes_success_headers(self):
        status, headers, body = self.request(chat('reject-native', stream=True))
        self.assertEqual(status, 400, body)
        self.assertEqual(headers['Content-Type'], 'application/json')
        self.assertNotIn(b'[DONE]', body)
        self.assertEqual(self.request(chat())[0], 200, 'Validation rejection poisoned the worker')

    def test_fragmented_body_preserves_headers_and_utf8(self):
        data = json.dumps(chat('Árvíztűrő tükörfúrógép' * 1200), ensure_ascii=False).encode()
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        try:
            client.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n'.encode())
            for offset in range(0, len(data), 257):
                client.sendall(data[offset:offset+257])
            response = http.client.HTTPResponse(client); response.begin()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())['choices'][0]['message']['content'], 'éé')
        finally:
            client.close()

    def test_queue_principal_cap(self):
        clients = []
        try:
            for _ in range(2):
                c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
                c.request('POST', '/v1/chat/completions', json.dumps(chat('delay:1000')),
                          {'Content-Type': 'application/json'})
                clients.append(c)
            # Both requests need to be admitted; the worker announces actual run entry.
            self.assertTrue(select.select([self.server.stdout], [], [], 5)[0])
            self.assertEqual(self.server.stdout.readline().strip(), 'RUN')
            status, _, body = self.request(chat())
            self.assertEqual(status, 429, body)
        finally:
            for client in clients:
                client.close()

    def test_rst_cancels_preoutput_and_next_request_recovers(self):
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        data = json.dumps(chat('delay:1500', stream=True)).encode()
        client.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n'.encode()+data)
        self.assertTrue(select.select([self.server.stdout], [], [], 5)[0])
        self.assertEqual(self.server.stdout.readline().strip(), 'RUN')
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        client.close()
        self.idle_metrics(1)
        status, _, body = self.request(chat())
        self.assertEqual(status, 200, body)
        summary = self.stop()
        self.assertGreaterEqual(summary['cancelled'], 1)

    def test_keepalive_repeated_requests_and_generation_reuse(self):
        client = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        try:
            ids = []
            for _ in range(12):
                client.request('POST', '/v1/chat/completions', json.dumps(chat()), {'Content-Type':'application/json'})
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                ids.append(json.loads(response.read())['id'])
            self.assertEqual(len(set(ids)), len(ids))
        finally:
            client.close()

    def test_empty_stream_and_output_limit(self):
        status, _, data = self.request(chat('empty', stream=True))
        self.assertEqual(status, 200)
        chunks = [json.loads(line[6:]) for line in data.decode().splitlines() if line.startswith('data: {')]
        self.assertEqual(chunks[0]['choices'][0]['delta']['role'], 'assistant')
        self.assertEqual(data.count(b'[DONE]'), 1)
        for stream in [False, True]:
            status, _, data = self.request(chat('length', stream=stream, max_tokens=3))
            self.assertEqual(status, 200)
            self.assertIn(b'"finish_reason":"length"', data)

    def test_pipelined_input_closes_after_first_without_second_inference(self):
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        data = json.dumps(chat()).encode()
        first = f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n'.encode()+data
        second = f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {len(data)}\r\n\r\n'.encode()+data
        try:
            client.sendall(first+second)
            wire = b''
            while True:
                chunk = client.recv(65536)
                if not chunk: break
                wire += chunk
            self.assertEqual(wire.count(b'HTTP/1.1 200'), 1, wire)
            self.assertIn(b'Connection: close', wire)
            self.assertIn(b'chatcmpl-test-process-1', wire)
            self.assertNotIn(b'chatcmpl-test-process-2', wire)
            self.assertEqual(self.request(chat())[0], 200)
        finally:
            client.close()

    def test_configured_credential_policy(self):
        self.assertEqual(self.request(chat(), headers={'Authorization':'Bearer wrong'})[0], 401)
        self.assertEqual(self.request(chat(), headers={'Authorization':'Bearer test-key'})[0], 200)

    def test_request_allocation_failures_are_bounded_and_recoverable(self):
        for offset in range(1, 13):
            with self.subTest(offset=offset):
                try:
                    status, _, _ = self.request(chat(stream=True), headers={'Authorization':f'Fault {offset}'})
                    self.assertIn(status, [200, 400, 413, 415, 500, 503])
                except (http.client.HTTPException, ConnectionError):
                    pass  # Failures after headers close the stream, never replay it.
                self.assertEqual(self.request(path='/health/live')[0], 200)
        self.assertEqual(self.request(chat())[0], 200)

    def test_options_are_preserved_through_worker_creation(self):
        status, _, body = self.request(chat('assert-options', seed=2**64-1, max_tokens=42,
            max_completion_tokens=42, temperature=.4, top_p=.8, stop=['END','STOP']))
        self.assertEqual(status, 200, body)

    def test_prefill_is_not_an_output_stall(self):
        status, _, body = self.request(chat('delay:500', stream=True))
        self.assertEqual(status, 200, body)
        self.assertIn(b'data: [DONE]', body)

    def test_total_deadline_during_preoutput(self):
        status, headers, body = self.request(chat('delay:2500', stream=True))
        request_id = headers['X-Request-ID']
        self.assertEqual(status, 504, body)
        self.assertEqual(headers['Content-Type'], 'application/json')
        self.assertNotIn(b'[DONE]', body)
        self.idle_metrics(1)
        self.assertEqual(self.request(chat())[0], 200)
        records=self.stop()['observations']
        final=[r for r in records if r['event']=='finished' and r['request_id']==request_id]
        self.assertEqual(len(final),1);self.assertEqual(final[0]['outcome'],'deadline')
        self.assertEqual(final[0]['error_code'],'deadline_exceeded')
        self.assertTrue(final[0]['cleanup_complete'])

    def test_incomplete_body_never_reaches_provider(self):
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n{"model"')
        client.shutdown(socket.SHUT_WR)
        try:
            response = client.recv(1024)
            self.assertNotIn(b'200 OK', response)
        finally:
            client.close()
        self.assertEqual(self.request(chat())[0], 200)
        self.assertEqual(self.stop()['creates'], 1)

    def test_fin_behind_unread_pipeline_cancels_active_work(self):
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        body = json.dumps(chat('delay:1500', stream=True)).encode()
        client.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n'.encode()+body)
        self.assertTrue(select.select([self.server.stdout], [], [], 5)[0])
        self.assertEqual(self.server.stdout.readline().strip(), 'RUN')
        client.sendall(b'GET /health/live HTTP/1.1\r\nHost: localhost\r\n\r\n')
        client.shutdown(socket.SHUT_WR)
        client.close()
        self.idle_metrics(1)
        self.assertEqual(self.request(chat())[0], 200)
        self.assertGreaterEqual(self.stop()['cancelled'], 1)

    def test_reset_during_stream(self):
        client = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        client.request('POST','/v1/chat/completions',json.dumps(chat('paced',stream=True)),{'Content-Type':'application/json'})
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(response.readline().startswith(b'data: '))
        client.sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0))
        response.close();client.close()
        # Reset only retires the transport synchronously. Wait for bounded native
        # cleanup before asserting that a fresh ordinary request is admitted.
        self.idle_metrics(1)
        self.assertEqual(self.request(chat())[0], 200)
        self.assertGreaterEqual(self.stop()['cancelled'], 1)

    def test_sigterm_lets_admitted_work_finish(self):
        """SIGTERM closes admission; the running request still finishes with
        200, readiness says draining meanwhile and new requests get 503."""
        running = self.running('delay:1500')
        self.server.send_signal(signal.SIGTERM)
        self.wait_until(lambda: self.request(path='/health/ready')[0] == 503, 'drain')
        self.assertEqual(self.health('/health/ready'), (503, {'status': 'draining'}))
        self.assertEqual(self.health('/health'), (503, {'status': 'draining'}))
        self.assertEqual(self.health('/health/live'), (200, {'status': 'live'}))
        self.assertEqual(self.metrics()['ifn_serving_ready'], 0)
        status, headers, body = self.request(chat())
        self.assertEqual((status, headers['Retry-After']), (503, '1'), body)
        self.assertIn(b'Server draining', body)
        status, _, body = running.result()
        self.assertEqual(status, 200, body)
        summary = self.stop()
        self.assertEqual((summary['run'], summary['unusable'], summary['cancelled']), (0, False, 0))
        self.assertEqual(self.outcomes(summary), {'completed': 1})
        self.assertEqual([o['event'] for o in summary['observations']].count('rejected'), 1)

    def test_sigterm_finishes_queued_work(self):
        """A request queued before SIGTERM is still dispatched and answered."""
        running = self.running('delay:300')
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            queued = pool.submit(self.request, chat())
            self.wait_until(lambda: self.metrics()['ifn_serving_queued_jobs'] == 1, 'queued')
            self.server.send_signal(signal.SIGTERM)
            self.assertEqual(running.result()[0], 200)
            status, _, body = queued.result()
        self.assertEqual(status, 200, body)
        summary = self.stop()
        self.assertEqual((summary['run'], summary['cancelled']), (0, 0))
        self.assertEqual(self.outcomes(summary), {'completed': 2})

    def test_second_signal_cancels(self):
        """A second SIGTERM cancels what the first let run (503), and the
        server still exits 0."""
        running = self.running('delay:1500')
        self.server.send_signal(signal.SIGTERM)
        self.wait_until(lambda: self.request(path='/health/ready')[0] == 503, 'drain')
        self.assertFalse(running.done())  # the first signal does not cancel
        self.server.send_signal(signal.SIGTERM)
        status, _, body = running.result()
        self.assertEqual(status, 503, body)
        summary = self.stop()
        self.assertEqual((summary['run'], summary['cancelled']), (0, 1))
        self.assertEqual(self.outcomes(summary), {'shutdown': 1})

    def test_drain_limit_cancels(self):
        """What still runs when the drain limit (500 ms here) expires is
        cancelled with 503; the process exits 0 once it has retired."""
        self.stop()
        self.start(IFN_HTTP_TEST_SHUTDOWN_MS='500')
        running = self.running('delay:1500')
        started = time.monotonic()
        self.server.send_signal(signal.SIGTERM)
        status, _, body = running.result()
        elapsed = time.monotonic() - started
        self.assertEqual(status, 503, body)
        self.assertGreaterEqual(elapsed, .5)
        self.assertLess(elapsed, 1.4)  # before the request's own 1.5 s
        summary = self.stop()
        self.assertEqual((summary['run'], summary['cancelled']), (0, 1))
        self.assertEqual(self.outcomes(summary), {'shutdown': 1})

    def tool_chat(self, content='calculate', **extra):
        return chat(content, tools=[dict(type='function', function=dict(name='calculator',
            parameters=dict(type='object', properties=dict(expression=dict(type='string')))))], **extra)

    def test_tools_collected_and_correlated_result(self):
        body=self.tool_chat()
        status,_,raw=self.request(body);self.assertEqual(status,200,raw)
        answer=json.loads(raw);choice=answer['choices'][0];self.assertEqual(choice['finish_reason'],'tool_calls')
        message=choice['message'];call=message['tool_calls'][0]
        self.assertEqual(json.loads(call['function']['arguments']),{'expression':'2+2'})
        body['messages'] += [message,dict(role='tool',tool_call_id=call['id'],content='4')]
        status,_,raw=self.request(body);self.assertEqual(status,200,raw)
        self.assertEqual(json.loads(raw)['choices'][0]['message']['content'],'The result is 4.')

    def test_pi_text_parts_and_invalid_multimodal_content(self):
        body=self.tool_chat()
        body['messages'][0]['content']=[dict(type='text',text='cal'),dict(type='text',text='culate')]
        status,_,raw=self.request(body);self.assertEqual(status,200,raw)
        self.assertEqual(json.loads(raw)['choices'][0]['finish_reason'],'tool_calls')
        for content in [[],[dict(type='image_url',image_url={'url':'example'})],
                        [dict(type='text',text=3)],[dict(type='text',text='x',unknown=True)]]:
            body['messages'][0]['content']=content
            status,_,raw=self.request(body);self.assertEqual(status,400,raw)
        status,_,raw=self.request(self.tool_chat());self.assertEqual(status,200,raw)

    def test_tools_stream_multiple_calls_and_usage(self):
        status,_,raw=self.request(self.tool_chat('two-calls',stream=True,stream_options=dict(include_usage=True),max_tokens=256))
        self.assertEqual(status,200,raw)
        frames=[json.loads(v[6:]) for v in raw.decode().splitlines() if v.startswith('data: {')]
        calls={}
        for f in frames:
            if not f['choices']:continue
            for c in f['choices'][0]['delta'].get('tool_calls',[]):
                acc=calls.setdefault(c['index'],dict(arguments=''))
                if 'id' in c:acc['id']=c['id']
                acc['arguments']+=c['function'].get('arguments','')
        self.assertEqual(len(calls),2);self.assertNotEqual(calls[0]['id'],calls[1]['id'])
        self.assertTrue(all(json.loads(c['arguments'])==dict(expression='2+2') for c in calls.values()))
        self.assertEqual(frames[-2]['choices'][0]['finish_reason'],'tool_calls')
        self.assertIn('usage',frames[-1]);self.assertTrue(raw.endswith(b'data: [DONE]\n\n'))

    def test_tools_split_validated_arguments(self):
        status,_,raw=self.request(self.tool_chat('split-arguments',stream=True,max_tokens=1024))
        self.assertEqual(status,200,raw)
        chunks=[json.loads(v[6:])['choices'][0]['delta'] for v in raw.decode().splitlines() if v.startswith('data: {')]
        calls=[c for d in chunks for c in d.get('tool_calls',[])]
        self.assertGreater(len(calls),1)
        self.assertIn('id',calls[0]);self.assertNotIn('id',calls[1])
        self.assertEqual(json.loads(''.join(c['function']['arguments'] for c in calls)),dict(expression='x'*600))

    def test_tools_invalid_choices_and_history_never_run(self):
        import copy
        bodies=[]
        for value in ['required',dict(type='function',function=dict(name='calculator')),True]:
            bodies.append(self.tool_chat(tool_choice=value))
        b=self.tool_chat();b['tools'][0]['function']['strict']=True;bodies.append(b)
        b=self.tool_chat();b['messages'].append(dict(role='tool',tool_call_id='unknown',content='4'));bodies.append(b)
        b=self.tool_chat(stop='STOP');bodies.append(b)
        b=self.tool_chat();b['tools']*=2;bodies.append(b)
        for b in bodies:
            status,_,raw=self.request(copy.deepcopy(b));self.assertEqual(status,400,raw)
        self.assertEqual(self.stop().get('creates'),0)

    def test_tools_none_and_invalid_native_turns(self):
        status,_,raw=self.request(self.tool_chat(tool_choice='none'));self.assertEqual(status,200,raw)
        self.assertNotIn('tool_calls',json.loads(raw)['choices'][0]['message'])
        for index,content in enumerate(['malformed-call','unknown-tool','truncated-call','force-call']):
            status,_,raw=self.request(self.tool_chat(content,**({'tool_choice':'none'} if content=='force-call' else {})))
            self.assertEqual(status,503,raw)
            self.idle_metrics(2+index)
        status,_,raw=self.request(self.tool_chat());self.assertEqual(status,200,raw)


    def test_tools_truncated_stream_has_no_success_terminal(self):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        c.request('POST','/v1/chat/completions',json.dumps(self.tool_chat('truncated-call',stream=True)),{'Content-Type':'application/json'})
        r=c.getresponse();self.assertEqual(r.status,200)
        try:data=r.read()
        except http.client.IncompleteRead as error:data=error.partial
        finally:c.close()
        self.assertIn(b'tool_calls',data);self.assertNotIn(b'[DONE]',data)
        self.assertNotIn(b'"finish_reason":"tool_calls"',data)
        self.idle_metrics(1)
        status,_,raw=self.request(self.tool_chat());self.assertEqual(status,200,raw)

    def test_tool_mode_output_limit_preserves_text_and_reasoning_policy(self):
        retired=0
        for stream in [False,True]:
            for content in ['limit-text','limit-think']:
                status,_,raw=self.request(self.tool_chat(content,stream=stream))
                self.assertEqual(status,200,raw)
                self.assertIn(b'"finish_reason":"length"',raw)
                self.assertNotIn(b'tool_calls',raw)
                if content=='limit-think':self.assertIn(b'Hidden thought',raw) # Host opts in.
                if content=='limit-text':self.assertEqual(raw.count(b'Partial answer'),1)
                if stream:self.assertEqual(raw.count(b'[DONE]'),1)
                retired+=1;self.idle_metrics(retired)
        self.assertEqual(self.request(self.tool_chat())[0],200)

    def test_incomplete_budget_is_non_retryable_before_headers(self):
        retired=0
        for stream in [False,True]:
            for content in ['limit-header','limit-call']+([] if stream else ['limit-after-call']):
                status,headers,raw=self.request(self.tool_chat(content,stream=stream))
                self.assertEqual(status,422,raw);self.assertNotIn('Retry-After',headers)
                error=json.loads(raw)['error']
                self.assertEqual(error['code'],'incomplete_generation')
                self.assertEqual(error['param'],'max_tokens')
                self.assertNotIn(b'tool_calls',raw)
                retired+=1;values=self.idle_metrics(retired)
                self.assertEqual(values['ifn_http_errors_total{status="503"}'],0)
        self.assertEqual(values['ifn_http_errors_total{status="422"}'],retired)
        self.assertEqual(self.request(self.tool_chat())[0],200)

    def test_streamed_incomplete_budget_has_error_and_no_success_terminal(self):
        status,_,raw=self.request(self.tool_chat('limit-stream-call',stream=True))
        self.assertEqual(status,200,raw)
        frames=[json.loads(v[6:]) for v in raw.decode().splitlines() if v.startswith('data: {')]
        self.assertTrue(any('tool_calls' in x['choices'][0]['delta'] for x in frames if 'choices' in x))
        self.assertEqual(frames[-1]['error']['code'],'incomplete_generation')
        self.assertNotIn(b'[DONE]',raw)
        self.assertFalse(any(x['choices'][0]['finish_reason'] for x in frames if x.get('choices')))
        values=self.idle_metrics(1)
        self.assertEqual(values['ifn_http_errors_total{status="422"}'],0) # Headers were already 200.
        self.assertEqual(values['ifn_http_incomplete_generations_total'],1)
        self.assertEqual(values['ifn_http_output_limits_total'],1)
        self.assertEqual(values['ifn_http_errors_total{status="503"}'],0)
        self.assertEqual(self.request(self.tool_chat())[0],200)

    def test_tool_request_allocation_faults_retire_owned_state(self):
        for offset in range(1,9):
            try:
                status,_,_=self.request(self.tool_chat(stream=True),headers={'Authorization':f'Fault {offset}'})
                self.assertIn(status,[200,400,413,500,503])
            except (http.client.HTTPException,ConnectionError):pass
            end=time.monotonic()+3
            while self.request(path='/health/ready')[0]!=200:
                self.assertLess(time.monotonic(),end);time.sleep(.005)
        status,_,raw=self.request(self.tool_chat());self.assertEqual(status,200,raw)

    def test_tool_stream_disconnect_does_not_contaminate_next_turn(self):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        c.request('POST','/v1/chat/completions',json.dumps(self.tool_chat('two-calls',stream=True,max_tokens=256)),{'Content-Type':'application/json'})
        sock=c.sock;r=c.getresponse();self.assertEqual(r.status,200)
        while True:
            line=r.readline();self.assertTrue(line,'Stream ended before a call')
            if b'tool_calls' in line:break
        if sock:sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0))
        r.close();c.close()
        self.idle_metrics(1)
        status,_,raw=self.request(self.tool_chat());self.assertEqual(status,200,raw)
        self.assertEqual(len(json.loads(raw)['choices'][0]['message']['tool_calls']),1)

    def test_tool_collected_budget_rejects_expansion_without_overwrite(self):
        self.stop()
        self.server=subprocess.Popen([PROGRAM],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
            env=dict(os.environ,IFN_HTTP_TEST_SMALL_ANSWER='1'))
        self.port=int(self.server.stdout.readline())
        status,_,raw=self.request(self.tool_chat('budget-answer',max_tokens=2048))
        self.assertEqual(status,503,raw);self.assertIn(b'budget',raw.lower())
        self.idle_metrics(1)
        status,_,raw=self.request(self.tool_chat());self.assertEqual(status,200,raw)


if __name__ == '__main__':
    unittest.main()
