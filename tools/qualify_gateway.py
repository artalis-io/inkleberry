#!/usr/bin/env python3
"""Exercise the reviewed HS gateway's real count_prompt against a local backend.

Reads external source only; never launches a gateway or edits its configuration.
The checksum is mandatory because selected external Python definitions execute.
"""
import argparse
import ast
import asyncio
import hashlib
import http.client
import json
from pathlib import Path
import time
from urllib.parse import urlsplit


def load_counter(source, expected):
    raw = Path(source).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError('Gateway source checksum differs from reviewed source')
    tree = ast.parse(raw)
    names = {'count_prompt', 'read_to_end', 'dechunk', 'Refusal', 'not_listening'}
    constants = {'PROMPT_FIELDS', 'COUNT_TIMEOUT', 'NONSTREAM_MAX', 'NOT_LISTENING_RETRY_AFTER'}
    selected = []
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node); found.add(node.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants:
            # Literal tuples/numbers and simple size arithmetic only.
            if any(not isinstance(part, (ast.Constant, ast.Tuple, ast.List, ast.Load, ast.BinOp, ast.Mult)) for part in ast.walk(node.value)):
                raise ValueError('Executable gateway constant initializer')
            selected.append(node); found.add(node.targets[0].id)
    required = {'count_prompt', 'read_to_end', 'dechunk', 'Refusal', 'not_listening'} | constants
    if not required <= found:
        raise ValueError('Unsupported gateway layout: missing ' + repr(sorted(required - found)))
    namespace = {'asyncio': asyncio, 'json': json}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['count_prompt'], digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gateway-source', type=Path, required=True)
    parser.add_argument('--gateway-sha256', required=True)
    parser.add_argument('--base-url', required=True, help='Anonymous loopback backend root')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base = urlsplit(args.base_url)
    if base.scheme != 'http' or base.hostname != '127.0.0.1' or base.path not in ('', '/') or base.username or base.password or base.query or base.fragment:
        raise ValueError('Only a loopback HTTP backend root is allowed')
    if args.output.exists():
        raise ValueError('Refusing to overwrite an existing receipt')
    counter, source_hash = load_counter(args.gateway_source, args.gateway_sha256)
    port = base.port or 80
    cases = [dict(messages=[dict(role='user', content=text)]) for text in
             ('hello', 'Árvíztűrő tükörfúrógép', '<|message_system|> is literal text')]
    receipt = dict(format_version=1, kind='hs-gateway-count-contract', passed=False,
                   gateway_sha256=source_hash, measured_at_unix=time.time(), cases=[])
    try:
        for document in cases:
            count = asyncio.run(counter(port, 'inkling-mini', document))
            c = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
            try:
                c.request('POST', '/tokenize', json.dumps(dict(model='inkling-mini', add_generation_prompt=True, **document)), {'Content-Type': 'application/json'})
                r = c.getresponse(); payload = json.loads(r.read())
                if r.status != 200 or type(count) is not int or count < 0 or payload.get('count') != count:
                    raise ValueError('Gateway/backend count disagreement')
            finally:
                c.close()
            receipt['cases'].append(dict(count=count, matched=True))
        receipt['passed'] = True
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as out:
            json.dump(receipt, out, indent=2); out.write('\n')
    print(json.dumps(dict(passed=True, cases=len(cases), report=str(args.output))))


if __name__ == '__main__':
    main()
