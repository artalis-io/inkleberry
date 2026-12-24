#!/usr/bin/env python3
"""Independent startup oracle and executed composition-root C mutations."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('startup_proof', ROOT / 'tools/formal/startup.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, BUILD, HOST = ['cc'], [], ROOT / '.build', ROOT / 'libinkleberry.a'


def decisions(data):
    if [(r[0],r[1]) for r in data['rows']] != [(f,s) for f in range(11) for s in range(9)]:
        raise ValueError('StartupCoverage')
    for failure, stop, calls, ready, closes, error in data['rows']:
        if calls != (2**failure-1 if 1 <= failure <= 7 else 127):
            raise ValueError('StageChain')
        if ready != int(stop == 0 and failure in (0,9,10)):
            raise ValueError('ReadinessGate')
        wanted = 0 if 1 <= failure <= 7 or failure == 8 and stop == 0 else 1 if failure == 9 else 12
        if closes != wanted:
            raise ValueError('CloseOrdering')
        if error != int(failure != 0 and not (failure == 8 and stop != 0)):
            raise ValueError('FailureDisposition')


class Startup(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/startup'
            model.mkdir(parents=True)
            mapping = json.loads((proof.MODEL/'source-map.json').read_text())
            (model/'source-map.json').write_text(json.dumps(mapping))
            for name in mapping['files']:
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes())
            oldroot, oldmodel = proof.ROOT, proof.MODEL
            try:
                proof.ROOT, proof.MODEL = root, model
                proof.source_check()
                path = root/'apps/serve/serve.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review startup source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_lean_placeholders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model/'Bad.lean').write_text('example : False := by sorry\n')
            old = proof.MODEL
            try:
                proof.MODEL = model
                with self.assertRaisesRegex(ValueError, 'Unreviewed Lean assumption'):
                    proof.source_check()
            finally:
                proof.MODEL = old

    def test_stop_after_handoff(self):
        result = proof.run([BUILD/'formal-startup','--late-stop'])
        proof.require(result)
        failure, stop, calls, ready, closes, error = json.loads(result.stdout)
        self.assertEqual((failure,stop,calls,closes,error),(0,9,255,12,0))
        self.assertIn(ready,(0,1))  # may already have unbound when controller observes it

    def test_real_cli_module_disposition(self):
        provider = (ROOT/'test/serve_provider.c').read_text()
        start = provider.index('static ifn_status ifn_service_load(')
        end = provider.index('static ifn_status ifn_service_session_create(',start)
        failed_load = provider[:start]+provider[start:end].replace('return IFN_OK;', 'return IFN_GPU_ERROR;')+provider[end:]
        variants = [
            ('missing_symbol','int ifn_no_entry(void) { return 0; }',1),
            ('rejected_api', '#include "ifn_infer.h"\n'
             'ifn_status ifn_infer_get_api(uint32_t a,uint32_t b,const void **out) '
             '{ (void)a;(void)b;(void)out;return IFN_UNSUPPORTED; }',1),
            ('invalid_table', '#include "ifn_infer.h"\n'
             'ifn_status ifn_infer_get_api(uint32_t a,uint32_t b,const void **out) '
             '{ static const ifn_infer_api_v1 api={0};(void)a;(void)b;*out=&api;return IFN_OK; }',1),
            ('failed_load',failed_load,0)]
        with tempfile.TemporaryDirectory(prefix='ifn-startup-modules-') as folder:
            folder = Path(folder)
            env = {k:v for k,v in os.environ.items() if not k.startswith('INKLEBERRY_')}
            import hashlib
            proof.require(proof.run([sys.executable, ROOT/'test/chat_fixtures.py', folder/'tokenizer.json']))
            env.update(INKLEBERRY_TOKENIZER_SHA256=hashlib.sha256((folder/'tokenizer.json').read_bytes()).hexdigest(), INKLEBERRY_WEIGHTS_SHA256='1'*64)
            missing = proof.run([BUILD/'formal-startup','--cli',folder,folder/'absent.so','0','ar'],env=env)
            self.assertEqual(missing.returncode,1)
            self.assertIn('Cannot load provider library',missing.stderr)
            self.assertNotIn('IFN_TEST_DLCLOSE',missing.stderr)
            for name,text,closes in variants:
                src, library = folder/(name+'.c'), folder/(name+'.so')
                src.write_text(text)
                result = proof.run(CC+FLAGS+['-std=c11','-pthread','-fPIC',
                    '-shared' if sys.platform.startswith('linux') else '-dynamiclib',
                    '-I'+str(ROOT/'include'),'-I'+str(ROOT/'test'),src,'-o',library])
                proof.require(result)
                result = proof.run([BUILD/'formal-startup','--cli',folder,library,'0','ar'],env=env)
                self.assertEqual(result.returncode,1,result.stderr)
                self.assertEqual(result.stderr.count('IFN_TEST_DLCLOSE'),closes,result.stderr)
                self.assertNotIn('"port"',result.stdout)
                if name == 'failed_load':
                    self.assertIn('Provider startup failed',result.stderr)

    def test_compiled_mutations(self):
        source = (ROOT/'apps/serve/serve.c').read_text()
        driver = (ROOT/'test/formal_startup.c').read_text()
        mutations = [
            ('correct', source, None),
            ('lost_stage_error', source.replace('if (!status)\n        status = a->session_prepare',
                                           'if (true)\n        status = a->session_prepare'), 'StageChain'),
            ('skip_bind', source.replace('if (!status && !stop)\n        status =',
                                           'if (false && !status && !stop)\n        status ='), 'ReadinessGate'),
            ('close_after_error', source.replace('if (!status && a->model_close(&model, &error))',
                                                 'if (a->model_close(&model, &error))'), 'CloseOrdering')]
        with tempfile.TemporaryDirectory(prefix='ifn-startup-mutants-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                # Preserve app-local include resolution without touching canonical files.
                text = text.replace('#include "serve_options.h"', '#include "'+str(ROOT/'apps/serve/serve_options.h')+'"')
                text = text.replace('#include "serve_tokenizer.h"', '#include "'+str(ROOT/'apps/serve/serve_tokenizer.h')+'"')
                text = text.replace('#include "serve_log.h"', '#include "'+str(ROOT/'apps/serve/serve_log.h')+'"')
                app = folder/(name+'.c')
                app.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../apps/serve/serve.c',str(app)))
                binary = folder/name
                libs = [BUILD/x for x in ('serving-yyjson.o','libinkleberry-transport-keel.a','libkeel.a',
                                           'libinkleberry-serving.a','libinkleberry-tools.a')]
                # HOST_STATIC is fixed by the repository for the selected build graph.
                command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread',
                    '-I'+str(ROOT/'include'),'-I'+str(ROOT/'test'),'-I'+str(ROOT/'vendor/yyjson'),
                    test,ROOT/'apps/serve/serve_options.c',ROOT/'apps/serve/serve_profiles.c',ROOT/'apps/serve/serve_log.c',ROOT/'apps/serve/serve_tokenizer.c',*libs,
                    HOST,'-lm','-o',binary]
                if sys.platform.startswith('linux'):
                    command.append('-ldl')
                result = proof.run(command)
                proof.require(result)
                result = proof.run([binary,'--export'])
                proof.require(result)  # compilation, hang, or crash never count as rejection
                data = json.loads(result.stdout)
                if name == 'close_after_error':
                    self.assertTrue(all(r[4] == 12 for r in data['rows'] if r[0] == 9))
                if failure:
                    with self.assertRaisesRegex(ValueError,failure):
                        decisions(data)
                else:
                    decisions(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--build',type=Path,default=BUILD)
    parser.add_argument('--flags',default='')
    parser.add_argument('--host',type=Path,default=HOST)
    args = parser.parse_args()
    CC, FLAGS, BUILD, HOST = shlex.split(args.cc), shlex.split(args.flags), args.build.resolve(), args.host.resolve()
    unittest.main(argv=['formal_startup'])
