"""Small suffix verification. Check publication and rollback at the target boundary."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from inkling2_small_suffix import SuffixTarget


@unittest.skipUnless(shutil.which("cc"), "C compiler required")
class Target(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = str(Path(tmp.name) / "suffix.so")
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC",
                        "-shared", Path(__file__).with_name("inkling2_small_suffix.c"),
                        "-o", cls.lib], check=True)

    def setUp(self):
        self.host = SimpleNamespace(ifn_small_text_verify_capacity=lambda: 32768)
        self.device = SimpleNamespace(lib=SimpleNamespace(ifn_small_cuda_verify_capacity=lambda: 32768))
        self.prompt = [1, 2, 3, 4, 0, 1, 2, 3]
        self.target = SuffixTarget(self.lib, self.host, [self.device]*2, self.prompt, 8)
        self.commits = []

    def advance(self, anchor, remaining, scores, eos=()):
        def evaluate(pair):
            self.assertEqual(pair, [anchor, 0])
            return scores

        return self.target.advance(anchor, remaining, eos, lambda token, predict: 7,
                                   evaluate, lambda *args: self.commits.append(args))

    def test_match_and_next_anchor(self):
        self.assertEqual(self.advance(4, 7, [0, 6]), [0, 6])
        self.assertEqual(self.advance(6, 5, None), [7])
        self.assertEqual(self.commits, [(10, 10, 2), (11, 11, 0)])
        self.assertEqual(self.target.history[8:11], [4, 0, 6])

    def test_reject_then_scalar(self):
        self.assertEqual(self.advance(4, 7, [5, 6]), [5])
        self.assertEqual(self.advance(5, 6, None), [7])
        self.assertEqual(self.target.history[8:10], [4, 5])
        self.assertEqual(self.commits, [(10, 9, 1), (10, 10, 0)])

    def test_matching_stop_does_not_publish_bonus(self):
        self.assertEqual(self.advance(4, 7, [0, 8], [0]), [0])
        self.assertEqual(self.commits, [(10, 9, 1)])

    def test_single_tail(self):
        self.assertEqual(self.advance(4, 1, None), [7])
        self.assertEqual(self.commits, [(9, 9, 0)])

    def test_no_publication_on_commit_error(self):
        def fail(*args):
            raise RuntimeError("stage failed")

        with self.assertRaises(RuntimeError):
            self.target.advance(4, 7, [], None, lambda pair: [0, 7], fail)
        self.assertEqual(self.target.events, [])
        self.assertEqual(self.target.position, 8)

    def test_refuse_short_rewind(self):
        short = SimpleNamespace(lib=SimpleNamespace(ifn_small_cuda_verify_capacity=lambda: 2048))
        with self.assertRaises(ValueError):
            SuffixTarget(self.lib, self.host, [self.device, short], self.prompt, 8)
