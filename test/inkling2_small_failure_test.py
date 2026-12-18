"""Small is process-scoped. No retries on uncertain device or host state."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from inkling2_small_text import CudaAttention, Loader


class Failure(unittest.TestCase):
    def assert_closed(self, loader):
        call = Mock()
        with self.assertRaisesRegex(RuntimeError, "discard the worker"):
            loader.step(call)
        with self.assertRaisesRegex(RuntimeError, "discard the worker"):
            loader.commit_target(call, None, 2, 1)
        with self.assertRaisesRegex(RuntimeError, "discard the worker"):
            with loader.lane(None, 1, None, 0):
                self.fail("admission after failure")
        call.assert_not_called()

    def test_partial_commit(self):
        for failure in range(3):
            with self.subTest(failure=failure):
                loader = Loader(None, None)
                calls = [Mock(return_value=int(i == failure)) for i in range(3)]
                for i, call in enumerate(calls[:2]):
                    lib = SimpleNamespace(ifn_small_cuda_sequence_commit=call)
                    loader.cuda_attention.append(SimpleNamespace(lib=lib, sequence=i,
                                                                check=CudaAttention.check))
                with self.assertRaises(RuntimeError):
                    loader.commit_target(calls[2], 2, 2, 1)
                self.assert_closed(loader)
                self.assertEqual([x.call_count for x in calls], [int(i <= failure) for i in range(3)])

    def test_execution_error(self):
        loader = Loader(None, None)
        self.assertEqual(loader.step(lambda: 700), 700)
        self.assert_closed(loader)

    def test_teardown_error(self):
        loader = Loader(None, None)
        library = Mock()
        library.ifn_small_text_destroy.side_effect = RuntimeError("device lost")
        with self.assertRaisesRegex(RuntimeError, "device lost"):
            with loader.lane(library, 1, None, 0):
                pass
        self.assert_closed(loader)
