#!/usr/bin/env python3
"""Inline image HTTP regressions; real sockets, fake GPU, no private fixtures."""
import base64
import json
from pathlib import Path
import struct
import sys
import zlib
sys.path.insert(0, str(Path(__file__).parent))
import serving_http as base
import unittest


# Synthetic 40x40 RGB JPEG, encoded once for deterministic dependency-free tests.
JPEG = '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAoACgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4kooor70+KCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA/9k='

def png(width=40, height=40):
    def chunk(name, value):
        data = name + value
        return struct.pack('>I', len(value)) + data + struct.pack('>I', zlib.crc32(data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress((b'\0' + b'\x12\x34\x56' * width) * height))
            + chunk(b'IEND', b''))


def image(url=None, text='What is shown?', **options):
    if url is None:
        url = 'data:image/png;base64,' + base64.b64encode(png()).decode()
    return base.chat([dict(type='image_url', image_url=dict(url=url)), dict(type='text', text=text)], **options)


class Images(base.Http):
    # Only image tests; the existing base suite runs independently unchanged.
    def setUp(self):
        self.start(IFN_HTTP_TEST_IMAGES='1')

    def test_images_without_function_tools(self):
        self.stop()
        self.start(IFN_HTTP_TEST_IMAGES='1', IFN_HTTP_TEST_IMAGES_ONLY='1')
        tools = [dict(type='function', function=dict(name='weather', parameters=dict(type='object')))]
        for request in (base.chat(tools=tools), image(tools=tools), image(tool_choice='auto')):
            self.assertEqual(self.request(request)[0], 400)
            self.assertEqual(self.request(request, '/tokenize')[0], 400)
        self.assertEqual(self.request(image())[0], 200)
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_anthropic_image_count_and_stream(self):
        headers = {'x-api-key': 'test-key', 'anthropic-version': '2023-06-01'}
        body = base.chat([dict(type='image', source=dict(type='base64', media_type='image/png',
                          data=base64.b64encode(png()).decode())), dict(type='text', text='What is shown?')])
        status, _, raw = self.request(body, '/v1/messages/count_tokens', headers=headers)
        self.assertEqual(status, 200, raw)
        count = json.loads(raw)['input_tokens']
        status, _, raw = self.request(dict(body, max_tokens=32), '/v1/messages', headers=headers)
        self.assertEqual(status, 200, raw)
        message = json.loads(raw)
        self.assertEqual(message['usage']['input_tokens'], count)
        status, _, raw = self.request(dict(body, max_tokens=32, stream=True), '/v1/messages', headers=headers)
        self.assertEqual(status, 200, raw)
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith('data: ')]
        self.assertEqual(events[0]['message']['usage']['input_tokens'], count)
        self.assertEqual(events[-1]['type'], 'message_stop')
        text = ''.join(e['delta']['text'] for e in events if e['type'] == 'content_block_delta')
        self.assertEqual(message['content'], [{'type': 'text', 'text': text}])
        body['messages'][0]['content'][0]['source'] = dict(type='url', url='https://example.com/image.png')
        self.assertEqual(self.request(dict(body, max_tokens=32), '/v1/messages', headers=headers)[0], 400)

    def test_image_count_and_usage(self):
        value = image(max_tokens=32)
        status, _, counted = self.request(image(), path='/tokenize')
        self.assertEqual(status, 200, counted)
        count = json.loads(counted)['count']
        status, _, body = self.request(value)
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)['usage']['prompt_tokens'], count)
        status, _, body = self.request(image(stream=True, stream_options=dict(include_usage=True)))
        self.assertEqual(status, 200, body)
        self.assertIn(b'data: [DONE]', body)
        self.assertIn(('"prompt_tokens":' + str(count)).encode(), body)
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_reject_remote_malformed_and_duplicate(self):
        for url in ['https://example.com/image.png', 'file:///etc/passwd',
                    'data:image/png;base64,AAAA?', 'data:image/png;base64,AAAA',
                    'data:image/png;base64,AA=A']:
            with self.subTest(url=url):
                self.assertEqual(self.request(image(url))[0], 400)
        self.assertEqual(self.request(image('data:image/gif;base64,AAAA'))[0], 415)
        value = image()
        value['messages'][0]['content'].append(value['messages'][0]['content'][0])
        self.assertEqual(self.request(value)[0], 400)
        self.assertEqual(self.request(image(tools=[]))[0], 400)
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_count_probes_but_decode_fails_cleanly(self):
        # Valid header, absent compressed image data: count must not decode.
        url = 'data:image/png;base64,' + base64.b64encode(png()[:-12]).decode()
        self.assertEqual(self.request(image(url), path='/tokenize')[0], 200)
        self.assertEqual(self.request(image(url))[0], 400)
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_jpeg_and_image_bound(self):
        # Synthetic 40x40 solid RGB JPEG; no runtime encoder dependency.
        jpeg = JPEG
        self.assertEqual(self.request(image('data:image/jpeg;base64,' + jpeg))[0], 200)
        oversized = 'data:image/png;base64,' + base64.b64encode(png(1000, 1000)).decode()
        self.assertEqual(self.request(image(oversized))[0], 413)
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_image_auth_and_disconnect_recovery(self):
        import socket, time
        for streaming in (False, True):
            value = image(stream=streaming)
            self.assertEqual(self.request(value, headers={'Authorization': 'Bearer wrong'})[0], 401)
            self.assertEqual(self.request(value, headers={'Authorization': 'Bearer test-key'})[0], 200)
        client = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        body = json.dumps(image(stream=True)).encode()
        client.sendall(('POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(body)).encode() + body)
        client.recv(4096)
        client.close()
        time.sleep(.1)
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_empty_idat_is_safe(self):
        value = png()
        empty = struct.pack('>I',0)+b'IDAT'+struct.pack('>I',zlib.crc32(b'IDAT'))
        value = value[:33]+empty+value[33:]
        self.assertEqual(self.request(image('data:image/png;base64,'+base64.b64encode(value).decode()))[0],200)
        self.assertEqual(self.request(base.chat())[0],200)

    def test_image_tool_round_trip(self):
        value = base.chat('Use the calculator.', tools=[dict(type='function',
            function=dict(name='calculator', parameters=dict(type='object')))])
        status, _, first = self.request(value)
        self.assertEqual(status, 200, first)
        assistant = json.loads(first)['choices'][0]['message']
        call = assistant['tool_calls'][0]
        result = dict(role='tool', tool_call_id=call['id'],
                      content=image()['messages'][0]['content'])
        value['messages'].extend([assistant, result])
        status, _, count = self.request(value, path='/tokenize')
        self.assertEqual(status, 200, count)
        status, _, answer = self.request(value)
        self.assertEqual(status, 200, answer)
        self.assertEqual(json.loads(answer)['usage']['prompt_tokens'], json.loads(count)['count'])
        self.assertIn('result is 4', json.loads(answer)['choices'][0]['message']['content'])
        self.assertIn(b'data: [DONE]', self.request(dict(value, stream=True))[2])
        result['tool_call_id'] = 'unmatched'
        self.assertEqual(self.request(value)[0], 400)
        result['tool_call_id'] = call['id']
        value['messages'].append(result)
        self.assertEqual(self.request(value)[0], 400)

    def test_pi_style_user_image_after_tool_result(self):
        value = base.chat('Use the calculator.', tools=[dict(type='function',
            function=dict(name='calculator', parameters=dict(type='object')))])
        status, _, first = self.request(value)
        self.assertEqual(status, 200, first)
        assistant = json.loads(first)['choices'][0]['message']
        call = assistant['tool_calls'][0]
        attachment = image(text='Attached image(s) from tool result:')['messages'][0]
        result = dict(role='tool', tool_call_id=call['id'], content='(see attached image)')
        value['messages'].extend([assistant, result, attachment])
        status, _, count = self.request(value, path='/tokenize')
        self.assertEqual(status, 200, count)
        status, _, answer = self.request(value)
        self.assertEqual(status, 200, answer)
        self.assertEqual(json.loads(answer)['usage']['prompt_tokens'], json.loads(count)['count'])
        self.assertIn(b'data: [DONE]', self.request(dict(value, stream=True))[2])
        value['messages'].pop(-2)
        self.assertEqual(self.request(value)[0], 400, 'Unresolved calls must block a user image')
        value['messages'].insert(-1, result)
        attachment['content'].append(attachment['content'][0])
        self.assertEqual(self.request(value)[0], 400, 'Only one image may be admitted')

    def test_latest_image_matches_explicit_history_marker(self):
        self.stop()
        self.start(IFN_HTTP_TEST_IMAGES='1', IFN_HTTP_TEST_LATEST_IMAGE='1')
        value = base.chat('Use the calculator.', tools=[dict(type='function',
            function=dict(name='calculator', parameters=dict(type='object')))])
        status, _, first = self.request(value)
        self.assertEqual(status, 200, first)
        assistant = json.loads(first)['choices'][0]['message']
        call = assistant['tool_calls'][0]
        older = image()['messages'][0]
        latest = image('data:image/png;base64,' + base64.b64encode(png(80, 40)).decode())['messages'][0]
        result = dict(role='tool', tool_call_id=call['id'], content='(see attached image)')
        value['messages'].extend([assistant, result, older, latest])
        status, _, count = self.request(value, path='/tokenize')
        self.assertEqual(status, 200, count)
        expected = json.loads(count)['count']
        original = older['content'][0]
        older['content'][0] = dict(type='text', text='[Earlier screenshot omitted]')
        status, _, explicit = self.request(value, path='/tokenize')
        self.assertEqual(status, 200, explicit)
        self.assertEqual(json.loads(explicit)['count'], expected)
        older['content'][0] = original
        status, _, answer = self.request(value)
        self.assertEqual(status, 200, answer)
        self.assertEqual(json.loads(answer)['usage']['prompt_tokens'], expected)
        status, _, stream = self.request(dict(value, stream=True,
                                               stream_options=dict(include_usage=True)))
        self.assertEqual(status, 200, stream)
        self.assertIn(b'data: [DONE]', stream)
        self.assertIn(('"prompt_tokens":' + str(expected)).encode(), stream)
        result['tool_call_id'] = 'missing'
        self.assertEqual(self.request(value)[0], 400)
        result['tool_call_id'] = call['id']
        original['image_url']['url'] = 'https://example.invalid/a.png'
        self.assertEqual(self.request(value)[0], 400)
        original['image_url']['url'] = 'data:image/png;base64,AAAA'
        self.assertEqual(self.request(value)[0], 200, 'Older compressed pixels are never decoded')
        latest['content'][0]['image_url']['url'] = 'data:image/png;base64,AAAA'
        self.assertEqual(self.request(value)[0], 400, 'Selected image must decode')

    def test_compare_pair_budget_and_usage(self):
        self.stop()
        self.start(IFN_HTTP_TEST_IMAGES='1', IFN_HTTP_TEST_COMPARE_IMAGES='1')

        def part(width, height):
            url = 'data:image/png;base64,' + base64.b64encode(png(width, height)).decode()
            return dict(type='image_url', image_url=dict(url=url))

        parts = [dict(type='text', text='Image A'), part(640, 640),
                 dict(type='text', text='Image B'), part(640, 640)]
        value = base.chat(parts)
        status, _, counted = self.request(value, path='/tokenize')
        self.assertEqual(status, 200, counted)
        expected = json.loads(counted)['count']
        status, _, body = self.request(value)
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)['usage']['prompt_tokens'], expected)
        status, _, body = self.request(dict(value, stream=True,
                                           stream_options=dict(include_usage=True)))
        self.assertEqual(status, 200, body)
        self.assertIn(b'data: [DONE]', body)
        self.assertIn(('"prompt_tokens":' + str(expected)).encode(), body)
        self.assertEqual(self.request(base.chat(parts + [part(40, 40)]))[0], 400)
        parts[3] = part(680, 640)
        self.assertEqual(self.request(base.chat(parts))[0], 413)
        parts[3] = part(80, 40)
        self.assertEqual(self.request(base.chat(parts))[0], 200)
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_native_uhd_admission_decode_and_budget(self):
        value = image('data:image/png;base64,' + base64.b64encode(png(3840, 2160)).decode())
        self.assertEqual(self.request(value, path='/tokenize')[0], 413)
        self.stop()
        self.start(IFN_HTTP_TEST_IMAGES='1', IFN_HTTP_TEST_UHD='1',
                   IFN_HTTP_TEST_COMPARE_IMAGES='1')
        status, _, counted = self.request(value, path='/tokenize')
        self.assertEqual(status, 200, counted)
        expected = json.loads(counted)['count']
        small = json.loads(self.request(image(), path='/tokenize')[2])['count']
        self.assertEqual(expected - small, 5183)
        status, _, body = self.request(value)
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)['usage']['prompt_tokens'], expected)
        value['messages'][0]['content'].append(image()['messages'][0]['content'][0])
        self.assertEqual(self.request(value)[0], 413, 'The pair shares the UHD budget')
        self.assertEqual(self.request(base.chat())[0], 200)

    def test_disabled_images(self):
        self.stop()
        self.start()
        self.assertEqual(self.request(image())[0], 400)

    def test_literal_markers_are_not_spans(self):
        # Ordinary text must never introduce additional canonical placeholder IDs.
        status, _, body = self.request(image(text='<|unused_200054|><|content_image|>'))
        self.assertEqual(status, 200, body)


if __name__ == '__main__':
    # Inheritance supplies lifecycle helpers, not duplicate text test collection.
    suite = unittest.TestSuite(Images(name) for name in Images.__dict__ if name.startswith('test_'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not result.wasSuccessful())
