"""Stdio MCP entry point. Inference is delegated over HTTP."""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

import httpx
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from .config import load_settings
from .inference import Ask, Inference, ToolError


def make_server(inference: Inference):
    server = Server("inkleberry", version="0.1.0")
    tools = [
        types.Tool(
            name="ask_inkleberry",
            description="Delegate a bounded task and supplied text to a configured Inkleberry model. "
                        "Omit model for the operator default. Use list_inkleberry_models to discover aliases.",
            inputSchema=Ask.model_json_schema(),
            annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=True),
        ),
        types.Tool(
            name="list_inkleberry_models",
            description="List operator-configured aliases for ask_inkleberry and the default alias.",
            inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
            annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=False),
        ),
    ]

    @server.list_tools()
    async def list_tools():
        return tools

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        # Validate here so malformed input never appears in SDK validation diagnostics.
        try:
            if name == "ask_inkleberry":
                result = await inference.ask(Ask.model_validate(arguments))
            elif name == "list_inkleberry_models" and not arguments:
                result = inference.models()
            else:
                raise ToolError("invalid_arguments", "Unknown tool or invalid tool arguments.")
        except ValidationError:
            result = {"code": "invalid_arguments", "message": "Arguments do not match the tool schema."}
        except ToolError as error:
            result = {"code": error.code, "message": str(error)}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=True))],
            structuredContent=result,
            isError="code" in result,
        )

    return server


async def run(settings):
    async with httpx.AsyncClient(
        follow_redirects=False,
        trust_env=False,
        timeout=None,
        limits=httpx.Limits(max_connections=settings.max_inflight),
    ) as client:
        server = make_server(Inference(settings, client))
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    # Configuration errors and protocol diagnostics may otherwise contain input values.
    logging.disable(logging.CRITICAL)
    try:
        settings = load_settings(args.config)
    except (OSError, ValueError):
        print("inkleberry-mcp: unreadable or invalid configuration; check the example.", file=sys.stderr)
        return 2
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("inkleberry-mcp: adapter stopped due to a transport or runtime error.", file=sys.stderr)
        return 1
    return 0
