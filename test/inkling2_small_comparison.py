#!/usr/bin/env python3
"""Exercise the Small evidence comparator without checkpoint weights."""

from array import array
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inkling2_small_reference as small


class Comparator(unittest.TestCase):
    def test_exact_capture_and_localized_divergences(self):
        manifest = dict(small.PROVENANCE, schema_version=small.SCHEMA, dtype="float32",
                        producer="huggingface-transformers",
                        transformer_revision=small.PIN["transformers"],
                        experts={probe: {f"{layer:02d}": list(range(small.TOP_K))
                                         for layer in range(small.LAYERS)}
                                 for probe in small.probes()})
        with tempfile.TemporaryDirectory() as work:
            reference, candidate = [Path(work) / label for label in ("reference", "candidate")]
            for directory in (reference, candidate):
                directory.mkdir()
                (directory / "manifest.json").write_text(json.dumps(manifest))
            for probe, name, size in small.layout():
                values = array("f", [1.0, 0.5])
                values.extend(array("f", [0.0]) * (size - 2))
                if sys.byteorder != "little":
                    values.byteswap()
                for directory in (reference, candidate):
                    (directory / f"{probe}.{name}.f32").write_bytes(values.tobytes())
            settings = SimpleNamespace(reference=reference, candidate=candidate, rms=0.01, max_abs=0.1)
            with redirect_stdout(io.StringIO()) as result:
                self.assertEqual(small.compare(settings), 0)
            self.assertTrue(json.loads(result.getvalue())["passed"])

            probe = next(small.probes())
            manifest["experts"][probe]["40"][-1] += 1
            (candidate / "manifest.json").write_text(json.dumps(manifest))
            for name in ("layer-39", "logits"):
                path = candidate / f"{probe}.{name}.f32"
                with path.open("r+b") as output:
                    # Zero the previously largest value to change the logit argmax.
                    output.write(bytes(4))
            with redirect_stdout(io.StringIO()) as result:
                self.assertEqual(small.compare(settings), 1)
            receipt = json.loads(result.getvalue())
            self.assertEqual(receipt["routing_differences"][0]["layer"], "40")
            failures = [row for row in receipt["rows"] if not row["passed"]]
            self.assertEqual([row["name"] for row in failures], ["layer-39", "weights-40", "logits"])
            self.assertEqual(failures[-1]["candidate_top"], 1)

            path = candidate / f"{probe}.logits.f32"
            path.write_bytes(b"short")
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "Malformed row"):
                small.compare(settings)


if __name__ == "__main__":
    unittest.main()
