#!/usr/bin/env python3
"""Mutation checks for the adapted lexical audit, without CUDA or model assets."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import check_audit_boundaries as a

class Boundaries(unittest.TestCase):
    def fixture(self, root):
        (root/'src').mkdir();(root/'include').mkdir()
        (root/'include/ifn.h').write_text('#include <stdint.h>\n')
        text='\n'.join('int '+name+'(void){return 0;}' for name in sorted(a.CONTROL_ROOTS))
        (root/'src/control.c').write_text(text)
    def test_nano_dependencies(self):
        for path, header in [('model/nemochonk/a.c', 'cpu/operators.h'),
                             ('model/nemochonk/a.h', 'device_cuda.h'),
                             ('engine/nemochonk/a.c', 'small/internal.h'),
                             ('model/nemochonk/a.c', 'cuda_runtime.h'),
                             ('cpu/nemochonk/a.c', 'infer/infer_executor.h'),
                             ('cuda/ordered_mx.hpp', 'model/nemochonk/text.h'),
                             ('cuda/ordered_bf16.hpp', 'mini_geometry.h'),
                             ('cpu/mxfp4.c', 'nemochonk/checkpoint.h')]:
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp)/'src'/path
                file.parent.mkdir(parents=True)
                file.write_text(f'#include "{header}"')
                self.assertEqual(len(list(a.model_edges(Path(tmp)))), 1)

    def test_model_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, header in [('src/model/mini/a.h', '../small/geometry.h'),
                                 ('src/model/mini_quant.h', 'small/quant.h'),
                                 ('src/core/quant_blocks.h', 'mini_precision.h'),
                                 ('src/core/state_layout.h', 'mini_state.h'),
                                 ('src/core/state_layout.h', 'small/state.h'),
                                 ('src/core/state_layout.h', 'engine/engine_internal.h'),
                                 ('src/engine/device_backend.h', 'weights_internal.h'),
                                 ('src/engine/device_cuda.h', 'mini_geometry.h'),
                                 ('src/engine/device_cuda.c', 'checked_cuda.h'),
                                 ('src/model/weights_internal.h', 'device_cuda.h'),
                                 ('src/engine/engine_vision_patch.h', 'weights_internal.h'),
                                 ('src/engine/small/a.c', 'mini/weights.h'),
                                 ('src/model/small/b.h', 'mini_geometry.h'),
                                 ('src/cpu/attention.c', 'small/geometry.h'),
                                 ('src/cpu/attention.h', 'mini_geometry.h'),
                                 ('src/cpu/attention.h', 'small_attention.h'),
                                 ('src/cpu/small_attention.h', 'decoder.h'),
                                 ('src/cpu/decoder.h', 'small_attention.h'),
                                 ('src/cpu/operators.h', 'decoder.h'),
                                 ('src/cpu/operators.c', 'mini_schedule.h'),
                                 ('src/cpu/weights.c', 'small/geometry.h'),
                                 ('src/core/expert_storage.h', 'mini_quant.h'),
                                 ('src/model/tensor_binding.h', 'small/geometry.h'),
                                 ('src/model/safetensors.c', 'inkling.h'),
                                 ('src/quant/a.h', 'model/geometry.h'),
                                 ('cuda/a.cuh', '../test/fixture.h'),
                                 ('experimental/small/a.c', 'docs/patch.h'),
                                 ('src/cpu/a.c', 'serving/ifn_http.h')]:
                p = root / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f'#include "{header}"')
                self.assertEqual(len(list(a.model_edges(root))), 1)
                p.write_text('#include <stdint.h>')
            (root/'src/cpu/attention.c').write_text('#include "attention.h"')
            self.assertEqual(list(a.model_edges(root)), [])
            (root/'experimental/small/build.sh').write_text('patch <docs/old.patch')
            self.assertEqual(len(list(a.model_edges(root))), 1)

    def test_executor_includes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, header in [('src/infer/infer_executor.h', 'ifn_engine.h'),
                                 ('src/model/vision_input.c', 'mini_geometry.h'),
                                 ('src/engine/vision_features.c', 'engine_internal.h'),
                                 ('src/infer/infer_vision_input.c', 'infer_mini.h'),
                                 ('src/infer/infer_handles.h', 'infer_internal.h'),
                                 ('src/infer/infer_lifecycle.h', 'infer_mini.h'),
                                 ('test/synthetic_provider.c', 'infer_inkling_io.h'),
                                 ('test/synthetic_executor.h', 'infer_internal.h'),
                                 ('test/synthetic_executor.c', 'ifn_infer_inkling.h'),
                                 ('test/synthetic_provider.h', 'infer_internal.h'),
                                 ('test/architecture_conformance.c', 'infer_lifecycle.h')]:
                p = root / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f'#if 0\n#include "{header}"\n#endif')
                self.assertEqual(len(list(a.model_edges(root))), 1)
                p.write_text('')

    def test_session_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/'src/engine/engine_batch.c'
            p.parent.mkdir(parents=True)
            for call in ('s->weights->backend.sync()', 's->weights -> config.device',
                         'ifn_cuda_event_sync(e)', 'ifn_cuda_stream_sync(stream)',
                         'ifn_cuda_malloc_host_pinned(p,n,0)', 'ifn_cuda_free_host(p)'):
                p.write_text(call)
                self.assertEqual(len(list(a.model_edges(root))), 1)
            p.write_text('s->device.completion.event_wait(c, e)')
            self.assertEqual(list(a.model_edges(root)), [])

    def test_clean_and_transitive_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            self.assertEqual(a.audit(root)[0],[])
            p=root/'src/control.c'
            p.write_text(p.read_text().replace('ifn_session_cancel(void){return 0;}','ifn_session_cancel(void){return ifn_a();}')+
                         '\nint ifn_a(void){return ifn_b();}\nint ifn_b(void){ifn_a();return malloc(4)!=0;}')
            self.assertTrue(any('ifn_session_cancel -> ifn_a -> ifn_b -> malloc' in s for s in a.audit(root)[0]))
    def test_indirect_allocator_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);p=root/'src/control.c'
            p.write_text(p.read_text().replace('ifn_session_cancel(void){return 0;}','ifn_session_cancel(void){return ctx->allocate(3)!=0;}'))
            self.assertTrue(any('allocate' in s for s in a.audit(root)[0]))
    def test_private_cuda_bridge_is_not_a_control_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);p=root/'src/control.c'
            for name in ['ifn_cuda_malloc','ifn_cuda_event_sync','ifn_launch_custom','cublasCreate']:
                base='\n'.join('int '+n+'(void){return 0;}' for n in sorted(a.CONTROL_ROOTS))
                p.write_text(base.replace('ifn_session_cancel(void){return 0;}','ifn_session_cancel(void){return '+name+'();}'))
                self.assertTrue(any(name in s for s in a.audit(root)[0]))
    def test_strings_comments_and_braces(self):
        s='/* malloc(4); { */ int ifn_a(void){ const char*s="\\\" } abort(0)"; // free(x)\n return 0;}'
        text=a.strip(s)
        self.assertEqual(len(text),len(s));self.assertEqual(text.count('\n'),s.count('\n'))
        self.assertEqual(set(a.functions(text)),{'ifn_a'})
        self.assertNotIn('abort',a.calls(text))
    def test_missing_roots_or_empty_tree_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(ValueError):a.audit(root)
            self.fixture(root);(root/'src/control.c').write_text('int ifn_other(void){return 0;}')
            self.assertTrue(any('Missing audited control root' in s for s in a.audit(root)[0]))
    def test_platform_calls_must_stay_in_platform_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            (root/'src/wrong.c').write_text('int ifn_x(void){return open("x",0);}')
            self.assertTrue(any('OS primitive' in s for s in a.audit(root)[0]))
            (root/'src/platform').mkdir()
            (root/'src/wrong.c').rename(root/'src/platform/host_posix.c')
            self.assertEqual(a.audit(root)[0],[])
    def test_public_sdk_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);p=root/'include/ifn.h'
            for sdk in ['windows.h','cuda_runtime.h','pthread.h','sys/mman.h']:
                p.write_text('#include <'+sdk+'>\n')
                self.assertTrue(any('SDK leaked' in s for s in a.audit(root)[0]))
            p.write_text('/* #include <cuda_runtime.h> */\n#include <stddef.h>\n')
            self.assertEqual(a.audit(root)[0],[])
    def test_platform_alternatives_are_both_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            for name,body in [('host_posix.c','return 0;'),('host_win.c','return malloc(4)!=0;')]:
                (root/'src'/name).write_text('int ifn_helper(void){'+body+'}')
            p=root/'src/control.c';p.write_text(p.read_text().replace('ifn_session_cancel(void){return 0;}','ifn_session_cancel(void){return ifn_helper();}'))
            self.assertTrue(any('ifn_helper -> malloc' in s for s in a.audit(root)[0]))
    def test_nested_sources_remain_audited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);(root/'src/engine').mkdir()
            p=root/'src/engine/control.c';(root/'src/control.c').rename(p)
            self.assertEqual(a.audit(root)[0],[])
            p.write_text(p.read_text().replace('ifn_session_cancel(void){return 0;}',
                'ifn_session_cancel(void){return malloc(4)!=0;}'))
            self.assertTrue(any('ifn_session_cancel -> malloc' in s for s in a.audit(root)[0]))

    def test_execution_backends_do_not_depend_on_each_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            cpu = root / 'src/cpu'
            gpu = root / 'cuda'
            cpu.mkdir()
            gpu.mkdir()
            (cpu / 'math.c').write_text('#include "cuda/bridge.h"\n')
            (gpu / 'math.cu').write_text('void ifn_launch(void) { ifn_cpu_depth(); }')
            findings = a.audit(root)[0]
            self.assertTrue(any('cpu backend depends on cuda' in s for s in findings))
            self.assertTrue(any('cuda backend depends on cpu' in s for s in findings))

    def test_small_cuda_does_not_depend_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            gpu = root / 'experimental/small/cuda'
            gpu.mkdir(parents=True)
            (gpu / 'math.hpp').write_text('#include "cpu/operators.h"')
            self.assertTrue(any('cuda backend depends on cpu' in s for s in a.audit(root)[0]))

    def test_unbalanced_input_rejected(self):
        with self.assertRaises(ValueError):a.functions('int ifn_bad(void){')
        with self.assertRaises(ValueError):a.strip('/* unclosed')

if __name__=='__main__':unittest.main()
