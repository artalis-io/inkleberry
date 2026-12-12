import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from inkleberry_mcp.config import Endpoint, Settings
from inkleberry_mcp.inference import Ask, Inference, ToolError


def event(data):
    return b"data: " + json.dumps(data).encode() + b"\r\n\r\n"


def stream(text="result", finish="stop"):
    return (
        event({"model": "reported", "choices": [{"index": 0, "delta": {"content": text}}]})
        + event({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        + event({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}})
        + b"data: [DONE]\r\n\r\n"
    )


def settings(**overrides):
    return Settings.model_validate({
        "default_model": "local",
        "models": {
            "local": {"endpoint": "local", "upstream_model": "local-id"},
            "gateway": {"endpoint": "gateway", "upstream_model": "gateway-id"},
        },
        "endpoints": {
            "local": {"base_url": "http://127.0.0.1:8888/v1", "allow_anonymous": True},
            "gateway": {"base_url": "https://gateway.example/v1", "api_key_env": "HS_TEST_KEY"},
        },
        **overrides,
    })


class Routing(unittest.IsolatedAsyncioTestCase):
    async def test_default_and_explicit_model(self):
        requests = []

        def upstream(request):
            requests.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream(finish="length"))

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            adapter = Inference(settings(), client)
            self.assertEqual(adapter.models()["default_model"], "local")
            with patch.dict(os.environ, {"HS_TEST_KEY": "test-key"}):
                result = await adapter.ask(Ask(task="Review", context=[{"label": "/label", "text": "supplied"}]))
                await adapter.ask(Ask(task="Compare", model="gateway", max_output_tokens=128))
        self.assertEqual(result["upstream_model"], "reported")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["usage"]["total_tokens"], 3)
        self.assertNotIn("authorization", requests[0].headers)
        self.assertEqual(requests[1].headers["authorization"], "Bearer test-key")
        self.assertEqual(str(requests[1].url), "https://gateway.example/v1/chat/completions")
        self.assertEqual(json.loads(requests[0].content)["model"], "local-id")
        self.assertEqual(json.loads(requests[1].content)["model"], "gateway-id")
        self.assertIn("supplied", json.loads(requests[0].content)["messages"][1]["content"])

    async def test_errors_without_retry_or_leaks(self):
        cases = [
            (302, b"", "upstream_rejected"),
            (401, b"private-key", "authorization"),
            (429, b"", "quota"),
            (503, b"", "unavailable"),
            (200, stream()[:-16], "upstream_protocol"),
            (200, stream("x" * 100), "output_limit"),
            (200, stream(finish="tool_calls"), "unsupported_result"),
            (200, b"data: " + b"x" * 65537, "upstream_protocol"),
        ]
        for status, body, code in cases:
            with self.subTest(code=code):
                attempts = []

                def upstream(request):
                    attempts.append(request)
                    return httpx.Response(status, content=body, headers={
                        "location": "https://other.invalid",
                        "content-type": "text/event-stream",
                    })

                async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
                    adapter = Inference(settings(max_output_bytes=32), client)
                    with self.assertRaises(ToolError) as error:
                        await adapter.ask(Ask(task="Review"))
                    self.assertEqual(error.exception.code, code)
                    self.assertNotIn("private-key", str(error.exception))
                    self.assertEqual(adapter.active.total(), 0)
                    self.assertEqual(len(attempts), 1)
                    with self.assertRaises(ToolError) as error:
                        await adapter.ask(Ask(task="Review", model="unknown"))
                    self.assertEqual(error.exception.code, "unknown_model")
                    self.assertEqual(len(attempts), 1)

    def test_endpoint_and_argument_validation(self):
        for url in ("http://gateway.example/v1", "https://user:token@host/v1",
                    "https://host/v1?key=value", "http://127.0.0.1:99999/v1",
                    "https://host\\@127.0.0.1/v1"):
            with self.assertRaises(ValidationError):
                Endpoint(base_url=url, api_key_env="KEY")
        with self.assertRaises(ValidationError):
            Ask.model_validate({"task": "Review", "endpoint": "private-key"})


class Stdio(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.opened = asyncio.Event()
        self.closed = asyncio.Event()
        self.upstream = await asyncio.start_server(self.handle_http, "127.0.0.1", 0)
        self.addAsyncCleanup(self.upstream.wait_closed)
        self.addCleanup(self.upstream.close)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        port = self.upstream.sockets[0].getsockname()[1]
        config = Path(self.directory.name) / "config.toml"
        config.write_text(f'''
default_model = "model"
max_inflight = 1
[models.model]
endpoint = "local"
upstream_model = "test-id"
[endpoints.local]
base_url = "http://127.0.0.1:{port}/v1"
allow_anonymous = true
''')
        self.process = await asyncio.create_subprocess_exec(
            str(Path(sys.executable).with_name("inkleberry-mcp")), "--config", str(config),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        self.addAsyncCleanup(self.stop)
        await self.send("initialize", 1, {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "integration-test", "version": "1"},
        })
        self.assertIn("result", await self.reply(1))
        await self.send("notifications/initialized")

    async def stop(self):
        if self.process.returncode is None:
            self.process.kill()
            await self.process.wait()

    async def send(self, method, request_id=None, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if request_id is not None:
            msg["id"] = request_id
        if params is not None:
            msg["params"] = params
        self.process.stdin.write(json.dumps(msg).encode() + b"\n")
        await self.process.stdin.drain()

    async def reply(self, request_id):
        message = json.loads(await asyncio.wait_for(self.process.stdout.readline(), 5))
        self.assertEqual(message["id"], request_id)
        return message

    async def call(self, request_id, task, **options):
        await self.send("tools/call", request_id, {
            "name": "ask_inkleberry", "arguments": {"task": task, **options},
        })

    async def handle_http(self, reader, writer):
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            size = next(int(line.split(b":", 1)[1]) for line in headers.splitlines()
                        if line.lower().startswith(b"content-length:"))
            payload = json.loads(await reader.readexactly(size))
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            await writer.drain()
            if "block" in payload["messages"][1]["content"]:
                self.opened.set()
                await reader.read()
                self.closed.set()
            else:
                for part in stream().splitlines(keepends=True):
                    writer.write(part)
                    await writer.drain()
                    await asyncio.sleep(0)
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_tools_and_client_cancellation(self):
        await self.send("tools/list", 2)
        tools = (await self.reply(2))["result"]["tools"]
        self.assertEqual({tool["name"] for tool in tools}, {"ask_inkleberry", "list_inkleberry_models"})
        await self.call(3, "block")
        await asyncio.wait_for(self.opened.wait(), 5)
        await self.call(4, "busy")
        self.assertEqual((await self.reply(4))["result"]["structuredContent"]["code"], "busy")
        await self.send("notifications/cancelled", params={"requestId": 3})
        await asyncio.wait_for(self.closed.wait(), 5)
        self.assertIn("cancelled", (await self.reply(3))["error"]["message"].lower())
        await self.call(5, "recover")
        self.assertEqual((await self.reply(5))["result"]["structuredContent"]["answer"], "result")

    async def test_deadline_and_stdio_eof(self):
        await self.call(2, "block", timeout_ms=100)
        self.assertEqual((await self.reply(2))["result"]["structuredContent"]["code"], "timeout")
        await asyncio.wait_for(self.closed.wait(), 5)
        self.opened.clear()
        self.closed.clear()
        await self.call(3, "block")
        await asyncio.wait_for(self.opened.wait(), 5)
        self.process.stdin.close()
        await asyncio.wait_for(self.closed.wait(), 5)
        self.assertEqual(await asyncio.wait_for(self.process.wait(), 5), 0)
        self.assertEqual(await self.process.stderr.read(), b"")


@unittest.skipUnless(os.environ.get("IFN_MCP_HTTP_FIXTURE"), "requires Inkleberry's HTTP fixture binary")
class NativeHttpFixture(unittest.IsolatedAsyncioTestCase):
    async def test_native_serving_frontend(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        server = await asyncio.create_subprocess_exec(
            os.environ["IFN_MCP_HTTP_FIXTURE"], stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            port = int(await asyncio.wait_for(server.stdout.readline(), 10))
            with tempfile.TemporaryDirectory() as work:
                config = Path(work) / "config.toml"
                config.write_text(f'''
default_model = "mini"
[models.mini]
endpoint = "loopback"
upstream_model = "inkling-mini"
[endpoints.loopback]
base_url = "http://127.0.0.1:{port}/v1"
api_key_env = "IFN_MCP_FIXTURE_KEY"
''')
                params = StdioServerParameters(
                    command=str(Path(sys.executable).with_name("inkleberry-mcp")),
                    args=["--config", str(config)],
                    env={"IFN_MCP_FIXTURE_KEY": "test-key"},
                )
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as mcp:
                        await mcp.initialize()
                        result = await mcp.call_tool(
                            "ask_inkleberry", {"task": "Synthetic integration", "model": "mini"}
                        )
                        self.assertFalse(result.isError, result.structuredContent)
                        self.assertEqual(result.structuredContent["upstream_model"], "inkling-mini")
        finally:
            server.terminate()
            await asyncio.wait_for(server.communicate(), 10)
