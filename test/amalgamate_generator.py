#!/usr/bin/env python3
"""Guard translation-unit isolation without modifying algorithm expressions."""
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import amalgamate

class NamespaceTests(unittest.TestCase):
    def test_functions_and_borrowed_names(self):
        text='''static int copy(int x) { return x; }
int use(void) { int (*cb)(int) = copy; return cb(2) + copy(3); }
int get(struct foreign *p) { return p->copy + p->result; }
const char *literal = "copy(result)"; /* copy must remain in comments */
'''
        value=amalgamate.namespace(text,'unit')
        self.assertIn('static int ifn_am_unit_copy(',value)
        self.assertIn('= ifn_am_unit_copy;',value)
        self.assertIn('ifn_am_unit_copy(3)',value)
        self.assertIn('p->copy + p->result',value)
        self.assertIn('"copy(result)"',value)
        self.assertIn('/* copy must remain in comments */',value)
    def test_numeric_and_member_tokens(self):
        text='''enum { E=1, H=2 };
static int state = 0;
float get(struct foreign x) { return 1E-4f + 0xEF + E + x.E + H + state; }
'''
        value=amalgamate.namespace(text,'unit')
        self.assertIn('1E-4f + 0xEF',value)
        self.assertIn('x.E',value)
        self.assertIn('ifn_am_unit_E + x.E + ifn_am_unit_H + ifn_am_unit_state',value)
    def test_optional_serving_stays_out_of_embedding(self):
        groups = amalgamate.sources()
        self.assertEqual(groups['SERVING'], ['src/serving/core.c'])
        for text in amalgamate.generated().values():
            self.assertNotIn('ifn_serving', text)
        manifest = (ROOT/'config/sources.mk').read_text()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'config').mkdir()
            path = root/'config/sources.mk'
            for invalid in [manifest + '\nUNKNOWN = src/serving/core.c\n',
                            '\n'.join(line for line in manifest.splitlines() if not line.startswith('SERVING_HEADERS'))]:
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    amalgamate.sources(root)

    def test_ambiguous_nested_private_headers_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'config').mkdir()
            (root/'config/sources.mk').write_text((ROOT/'config/sources.mk').read_text())
            for folder in ('core','model'):
                (root/'src'/folder).mkdir(parents=True)
                (root/'src'/folder/'internal.h').write_text('/* duplicate basename */\n')
            with self.assertRaisesRegex(ValueError,'Ambiguous private header'):
                amalgamate.generated(root)

    def test_ambiguous_native_source_basenames_fail_build(self):
        result=subprocess.run(['make','-n','HOST=src/core/foundation.c src/model/foundation.c','all'],
            cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Canonical native C sources must have unique basenames',result.stderr)

    def test_gpu_inline_phases_stay_out_of_cpu_amalgamation(self):
        text = amalgamate.generated()['dist/ifn.c']
        self.assertIn('#define IFN_AMALGAMATION_INTERNAL 1', text)
        self.assertIn('#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)', text)
        self.assertTrue(text.endswith('#undef IFN_AMALGAMATION_INTERNAL\n'))

    def test_outputs_are_hermetic(self):
        outputs=amalgamate.generated()
        for name,text in outputs.items():
            self.assertNotIn('#include "internal.h"',text)
            self.assertNotIn('#include "ifn_chat.h"',text)
            self.assertNotIn(str(ROOT),text)
        self.assertIn('#include "ifn.h"',outputs['dist/ifn.c'])
        self.assertIn('#ifdef IFN_ENABLE_CUDA',outputs['dist/ifn.c'])

if __name__=='__main__':unittest.main()
