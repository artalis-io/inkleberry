#!/usr/bin/env python3
"""Formatting includes optional evaluation C without depending on it in packages."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FormatScope(unittest.TestCase):
    def test_optional_evaluation_and_generated_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'tools').mkdir()
            script = root/'tools/format.sh'; shutil.copyfile(ROOT/'tools/format.sh', script)
            formatter = root/'fake-format'
            formatter.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                'if "--version" in sys.argv: print("clang-format version 18.1.8")\n'
                'else:\n with open(os.environ["FORMAT_LOG"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n')
            formatter.chmod(0o755)
            log = root/'calls'
            env = dict(os.environ, CLANG_FORMAT=str(formatter), FORMAT_LOG=str(log))
            subprocess.run(['sh', str(script), '--check'], env=env, check=True)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertFalse(any(p.startswith('eval/') for call in calls for p in call))
            self.assertIn('src/engine/engine_runtime.c', calls[0])
            paths = ['eval/client.c', 'eval/tool_use/worker.c', 'eval/diagnostics/prompt tokens.c',
                     'eval/build/generated.c', 'eval/tool_use/build/generated.c', 'eval/__pycache__/generated.c']
            for name in paths:
                p = root/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('fixture')
            log.unlink()
            subprocess.run(['sh', str(script), '--check'], env=env, check=True)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            checked = [p for call in calls for p in call if p.startswith('eval/')]
            self.assertEqual(set(checked), set(paths[:3]))
            self.assertTrue(all('--dry-run' in call and '--Werror' in call for call in calls))


if __name__ == '__main__':
    unittest.main()
