"""Inkling tool protocol and safe calculator, entirely outside inference."""
import ast
import json
import re

MODEL, SYSTEM, USER, TOOL = 200001, 200002, 200000, 200003
TEXT, THINK, XML, INVOKE, END, EOS = 200004, 200008, 200024, 200049, 200010, 200006
TAGS = {MODEL: '<|message_model|>', SYSTEM: '<|message_system|>', USER: '<|message_user|>',
        TOOL: '<|message_tool|>', TEXT: '<|content_text|>', XML: '<|content_xml|>',
        THINK: '<|content_thinking|>', INVOKE: '<|content_invoke_tool_json|>', END: '<|end_message|>', EOS: '<|content_model_end_sampling|>'}
SPEC = {'type': 'function', 'name': 'calculator',
        'description': 'Evaluate an integer arithmetic expression exactly. Supports +, -, *, and parentheses.',
        'parameters': {'type': 'object', 'properties': {'expression': {'type': 'string'}},
                       'required': ['expression'], 'additionalProperties': False}}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('Duplicate JSON key')
        out[key] = value
    return out


def calculate(expression):
    if not isinstance(expression, str) or not 0 < len(expression) <= 256 or not re.fullmatch(r'[0-9+*()\- \t]+', expression):
        raise ValueError('Unsupported calculator expression')
    try:
        root = ast.parse(expression.strip(), mode='eval')
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ValueError('Invalid calculator syntax') from error
    if sum(1 for _ in ast.walk(root)) > 64:
        raise ValueError('Calculator expression too large')

    def visit(node, depth=0):
        if depth > 12:
            raise ValueError('Calculator expression too deep')
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9:
            result = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = visit(node.operand, depth + 1) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            result = left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) else left * right
        else:
            raise ValueError('Unsupported calculator operation')
        if abs(result) > 10**18:
            raise ValueError('Calculator result out of range')
        return result
    return visit(root.body)


def validate_call(call):
    if (type(call) is not dict or set(call) != {'name', 'args'} or call['name'] != 'calculator' or
            type(call['args']) is not dict or set(call['args']) != {'expression'}):
        raise ValueError('Unknown tool or invalid arguments')
    calculate(call['args']['expression'])
    return call


def parse_turn(tokens, decode):
    if (not isinstance(tokens, list) or not 0 < len(tokens) <= 2048 or
            any(type(t) is not int or not 0 <= t < 200058 for t in tokens) or tokens[-1] != EOS):
        raise ValueError('Incomplete or invalid model turn')
    at, frames, reasoning = 0, [], None
    while at < len(tokens) - 1:
        if len(frames) >= 4 or tokens[at] != MODEL:
            raise ValueError('Invalid assistant framing')
        at += 1
        start = at
        while at < len(tokens) and tokens[at] < 199998:
            at += 1
        name = decode(tokens[start:at]) if at > start else ''
        if at >= len(tokens) or tokens[at] not in (TEXT, THINK, INVOKE):
            raise ValueError('Unsupported output section')
        section = tokens[at]
        at += 1
        start = at
        while at < len(tokens) and tokens[at] < 199998:
            at += 1
        if at == start or at >= len(tokens) or tokens[at] != END:
            raise ValueError('Unterminated or unsupported output body')
        body = decode(tokens[start:at])
        if '\ufffd' in body or any(ord(c) < 32 and c not in '\n\t\r' for c in body):
            raise ValueError('Invalid decoded text')
        at += 1
        if section == THINK:
            if name or frames or reasoning is not None:
                raise ValueError('Unexpected reasoning section')
            reasoning = body
        elif section == TEXT:
            if name:
                raise ValueError('Unexpected named final answer')
            frames.append(('final', body))
        else:
            try:
                call = json.loads(body, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
            except (json.JSONDecodeError, RecursionError) as error:
                raise ValueError('Malformed tool JSON') from error
            validate_call(call)
            if name != call['name']:
                raise ValueError('Header/payload tool name mismatch')
            frames.append(('call', call))
    if at != len(tokens) - 1 or not frames:
        raise ValueError('Invalid turn termination')
    if any(kind == 'final' for kind, _ in frames):
        if len(frames) != 1:
            raise ValueError('Mixed calls and final answer')
        return {'final': frames[0][1], 'calls': [], 'reasoning': reasoning}
    return {'final': None, 'calls': [call for _, call in frames], 'reasoning': reasoning}


class Conversation:
    def __init__(self, codec, prompt, scope):
        if not isinstance(scope, bytes) or not 1 <= len(scope) <= 64:
            raise ValueError('Host scope required')
        self.codec, self.scope = codec, scope
        self.history, self.calls, self.turns, self.cancelled, self.finished = [], [], 0, False, False
        self.tag(SYSTEM); self.data('tool_declare'); self.tag(XML); self.data(canonical([SPEC])); self.tag(END)
        self.tag(SYSTEM); self.tag(TEXT); self.data('Thinking effort level: 0'); self.tag(END)
        self.tag(USER); self.tag(TEXT); self.data(prompt); self.tag(END)

    def tag(self, token):
        encoded = self.codec.encode(TAGS[token], special=True)
        if encoded != [token]:
            raise ValueError('Checkpoint control token mismatch')
        self.history.extend(encoded)

    def data(self, value):
        self.history.extend(self.codec.encode(value, special=False))

    def accept(self, tokens, execute=calculate):
        if self.cancelled:
            raise ValueError('Conversation cancelled')
        if self.finished:
            raise ValueError('Conversation already finished')
        if self.turns >= 4:
            raise ValueError('Tool round budget exceeded')
        turn = parse_turn(tokens, self.codec.decode)
        # parse_turn validates the ENTIRE batch before the first dispatch.
        results = []
        for call in turn['calls']:
            if self.cancelled:
                raise ValueError('Conversation cancelled before dispatch')
            value = execute(call['args']['expression'])
            if type(value) is not int or abs(value) > 10**18:
                raise ValueError('Invalid tool result')
            results.append({'call_id': f'call-{len(self.calls) + len(results)}',
                            'name': call['name'], 'args': dict(call['args']), 'result': value})
        if self.cancelled:
            raise ValueError('Conversation cancelled before publication')
        previous = self.history[:]
        try:
            self.history.extend(tokens)
            for item in results:
                self.tag(TOOL); self.data(item['name']); self.tag(TEXT)
                self.data(canonical({'result': item['result']})); self.tag(END)
        except BaseException:
            self.history = previous
            raise
        self.turns += 1
        self.calls.extend(results)
        self.finished = turn['final'] is not None
        return turn['final']
