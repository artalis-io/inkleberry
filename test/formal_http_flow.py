#!/usr/bin/env python3
"""HTTP flow guard regressions: source drift and compiling actual C mutants."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('http_flow_proof', ROOT / 'tools/formal/http_flow.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC = ['cc']
BUILD = ROOT / '.build'
FLAGS = []


def decisions(data):
    rows = data['rows']
    if any(row[1:4] != [1,0,0] for row in rows if row[0] in [2,3]):
        raise ValueError('LosslessBlocked: blocked frame must remain pending without finish/abort')
    if any(row[3] != 1 or row[2] != 0 for row in rows if row[0] >= 4):
        raise ValueError('FatalWriteAborts: failed/possibly partial write must abort, never replay')
    if any(row[4] != 1 for row in rows):
        raise ValueError('BoundedBlockedVisit: one pending frame cannot spin on BLOCKED')
    if rows[:2] != [[0,0,0,0,1],[1,0,1,0,1]]:
        raise ValueError('SuccessFinishesOnlyTerminal')


class HttpFlow(unittest.TestCase):
    def test_source_edit_requires_explicit_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/http-flow'
            model.mkdir(parents=True)
            mapping = json.loads((proof.MODEL / 'source-map.json').read_text(encoding='utf-8'))
            (model / 'source-map.json').write_text(json.dumps(mapping), encoding='utf-8')
            for name in mapping['files']:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            oldroot, oldmodel = proof.ROOT, proof.MODEL
            try:
                proof.ROOT, proof.MODEL = root, model
                proof.source_check()
                path = root / 'src/serving/http/server.c'
                path.write_bytes(path.read_bytes() + b'\n/* ordering changed */\n')
                with self.assertRaisesRegex(ValueError, 'Review HTTP flow source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_lean_placeholders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model / 'Bad.lean').write_text('example : False := by sorry\n', encoding='utf-8')
            old = proof.MODEL
            try:
                proof.MODEL = model
                with self.assertRaisesRegex(ValueError, 'Unreviewed Lean assumption'):
                    proof.source_check()
            finally:
                proof.MODEL = old

    def test_actual_c_guards_and_named_mutations(self):
        source = (ROOT / 'src/serving/http/server.c').read_text(encoding='utf-8')
        driver = (ROOT / 'test/formal_http_flow.c').read_text(encoding='utf-8')
        mutations = [
            ('correct', source, None),
            ('drop', source.replace('if (status == IFN_TRANSPORT_BLOCKED)\n                    break;',
                'if (status == IFN_TRANSPORT_BLOCKED) { j->frame_bytes = 0; break; }'), 'LosslessBlocked'),
            ('replay', source.replace('if (status == IFN_TRANSPORT_BLOCKED)\n                    break;',
                'if (status == IFN_TRANSPORT_BLOCKED || status == IFN_TRANSPORT_ERROR) break;'), 'FatalWriteAborts'),
            ('spin', source.replace('if (status == IFN_TRANSPORT_BLOCKED)\n                    break;',
                'if (status == IFN_TRANSPORT_BLOCKED) continue;'), 'BoundedBlockedVisit')]
        with tempfile.TemporaryDirectory(prefix='ifn-http-flow-mutation-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(source, text, 'Mutation no longer matches production code')
                core = folder / (name + '.c')
                core.write_text(text, encoding='utf-8')
                test = folder / ('driver-' + name + '.c')
                test.write_text(driver.replace('../src/serving/http/server.c', core.as_posix()), encoding='utf-8')
                binary = folder / name
                result = proof.run(CC + FLAGS + ['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread',
                                        '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'test'),
                                        '-I' + str(ROOT / 'vendor/yyjson'), test,
                                        BUILD / 'serving-yyjson.o', BUILD / 'libinkleberry-serving.a',
                                        '-lm', '-o', binary])
                proof.require(result)  # compilation failure is never accepted as mutation detection
                result = proof.run([binary, '--export'])
                proof.require(result)  # nor a crash
                data = json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError, failure):
                        decisions(data)
                else:
                    decisions(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc', default='cc')
    parser.add_argument('--build', type=Path, default=ROOT / '.build')
    parser.add_argument('--flags', default='')
    args, rest = parser.parse_known_args()
    CC = shlex.split(args.cc)
    BUILD = args.build.resolve()
    FLAGS = shlex.split(args.flags)
    unittest.main(argv=[__file__] + rest)
