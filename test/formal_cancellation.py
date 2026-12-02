#!/usr/bin/env python3
"""The model/source guard must reject even non-constant source edits."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('cancel_proof',ROOT/'tools/formal/cancellation.py')
proof=importlib.util.module_from_spec(spec);spec.loader.exec_module(proof)

class Mapping(unittest.TestCase):
    def test_source_edit_requires_review_even_with_identical_exported_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);model=root/'formal/cancellation';model.mkdir(parents=True)
            mapping=json.loads((ROOT/'formal/cancellation/source-map.json').read_text(encoding='utf-8'))
            (model/'source-map.json').write_text(json.dumps(mapping))
            for name in mapping['files']:
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes())
            oldroot,oldmodel=proof.ROOT,proof.MODEL
            try:
                proof.ROOT,proof.MODEL=root,model;proof.source_check()
                path=root/'src/infer/infer_request.c'
                path.write_text(path.read_text(encoding='utf-8')+'\n/* changed ordering needs explicit model review */\n')
                with self.assertRaisesRegex(ValueError,'Review cancellation model/source mapping'):
                    proof.source_check()
            finally:proof.ROOT,proof.MODEL=oldroot,oldmodel

    def test_lean_placeholder_is_not_an_allowed_proof(self):
        with tempfile.TemporaryDirectory() as folder:
            model=Path(folder);(model/'Bad.lean').write_text('example : False := by sorry\n')
            old=proof.MODEL
            try:
                proof.MODEL=model
                with self.assertRaisesRegex(ValueError,'Unreviewed Lean assumption'):proof.source_check()
            finally:proof.MODEL=old

if __name__=='__main__':unittest.main()
