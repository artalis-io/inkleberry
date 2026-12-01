#!/usr/bin/env python3
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from compare_phase_reference import ids_hash,code_check

class Reference(unittest.TestCase):
 def test_token_identity_is_little_endian_and_bounded(self):
  self.assertEqual(ids_hash([1,200006]),hashlib.sha256(struct.pack('<ii',1,200006)).hexdigest())
  for ids in [[],[True],[1.0],[-1],[200058]]:
   with self.assertRaises(ValueError):ids_hash(ids)
 def test_invalid_code_is_never_compiled_or_executed(self):
  for source in ['I cannot do that.','f00: int f00(void) { return 0; }','int main(void) { for (;;) {} }']:
   with patch('compare_phase_reference.subprocess.run') as child,tempfile.TemporaryDirectory() as d:
    self.assertFalse(any(code_check(source,Path(d)/'case').values()));child.assert_not_called()
 @unittest.skipIf(sys.platform=='win32','HF reference collector is Linux-only')
 def test_restricted_generated_functions_compile_and_return_expected_values(self):
  source='\n'.join(f'int f{i:02d}(void) {{ return {i}; }}' for i in range(48))
  for wrapped in [source,'```C\n'+source+'\n```']:
   with tempfile.TemporaryDirectory() as d:self.assertTrue(all(code_check(wrapped,Path(d)/'case').values()))
 def test_existing_workspace_is_not_overwritten(self):
  source='\n'.join(f'int f{i:02d}(void) {{ return {i}; }}' for i in range(48))
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(FileExistsError):code_check(source,Path(d))
if __name__=='__main__':unittest.main()
