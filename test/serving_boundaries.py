#!/usr/bin/env python3
"""Mutation tests for transport isolation and immutable dependency pins."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import check_serving_boundaries as boundaries
import check_serving_dependencies as dependencies


class BoundaryTests(unittest.TestCase):
    def test_current_tree(self):
        self.assertGreater(boundaries.verify(ROOT), 1)
        self.assertEqual(dependencies.verify(ROOT)[0][1], '3.6.0')

    def test_concrete_network_concepts_are_rejected_above_adapter(self):
        for changed, injected in [('src/serving/tools/inkling.c', '\n#include <serving/ifn_http.h>\n'),
                                  ('src/serving/http/server.c', '\n#include <serving/ifn_tools_inkling.h>\n'),
                                  ('src/serving/http/server.c', '\nKlHttpResponse *ifn_bad;\n'),
                                  ('include/serving/ifn_transport.h', '\n#include <keel/async.h>\n'),
                                  ('src/serving/http/server.c', '\n#include <systemd/sd-daemon.h>\n'),
                                  ('src/serving/core.c', '\nvoid ifn_bad(void){kl_async_cancel(0,0);}\n'),
                                  ('src/serving/core.c', '\nvoid ifn_bad(void){printf("request");}\n'),
                                  ('src/serving/http/server.c', '\nvoid ifn_bad(void){ifn_serve_log_observe(0,0);}\n'),
                                  ('include/serving/ifn_http.h', '\n#include "../../apps/serve/serve_log.h"\n'),
                                  ('src/serving/transports/keel/transport.c', '\n#include <yyjson.h>\n')]:
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(ROOT/'src/serving', root/'src/serving')
                shutil.copytree(ROOT/'include/serving', root/'include/serving')
                with (root/changed).open('a') as out:
                    out.write(injected)
                with self.assertRaises(ValueError):
                    boundaries.verify(root)

    def test_dependency_changes_and_extra_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'vendor/dep').mkdir(parents=True); (root/'config').mkdir()
            source = root/'vendor/dep/dep.c'; source.write_text('original')
            dependency = dict(name='dep', version='1', commit='0'*40, root='vendor/dep',
                files={'vendor/dep/dep.c': hashlib.sha256(source.read_bytes()).hexdigest()})
            (root/'config/serving-dependencies.json').write_text(json.dumps(dict(dependencies=[dependency])))
            dependencies.verify(root)
            source.write_text('changed')
            with self.assertRaises(ValueError):
                dependencies.verify(root)
            source.write_text('original'); (root/'vendor/dep/injected.c').write_text('unreviewed')
            with self.assertRaises(ValueError):
                dependencies.verify(root)


if __name__ == '__main__':
    unittest.main()
