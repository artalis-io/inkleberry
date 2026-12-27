#!/usr/bin/env python3
"""Jev Bush-style source boundary checks adapted to IFN's status/lease contract.

Traversal/lexical approach adapted from artalis-io/jev-bush tools/
check_error_boundaries.py and check_parallel_regions.py at 85fd51f
(BSD-0-Clause, Copyright 2026 Artalis). This is a lexical regression guard,
not a C/C++ parser or proof about indirect calls and preprocessor expansion.
"""
import argparse
from collections import deque
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CONTROL_ROOTS = {
    'ifn_version', 'ifn_status_string', 'ifn_last_error', 'ifn_native_diagnostic_get',
    'ifn_size_add', 'ifn_size_mul', 'ifn_size_align', 'ifn_session_cancel',
    'ifn_infer_request_cancel', 'ifn_infer_request_progress',
}
# Indirect allocator/backend members are deliberately terminal names too.
BLOCKING = {
    'malloc','calloc','realloc','free','allocate','release','sync','open','fopen',
    'read','write','fread','fwrite','fclose','fprintf','printf','puts','fputs',
    'sleep','usleep','nanosleep','pthread_mutex_lock','mtx_lock',
    'ifn_file_map_open','ifn_file_map_close','cudaMalloc','cudaFree',
    'cudaDeviceSynchronize','cudaStreamSynchronize','ifn_cuda_stream_sync',
    'pinned_allocate','pinned_release','event_create','event_destroy','event_record','event_wait',
    'ifn_cuda_alloc','ifn_cuda_free','ifn_cuda_enter','ifn_cuda_leave',
    'abort','exit','_Exit','quick_exit','longjmp','setjmp','system','popen',
}
OS_CALLS = {'open','close','fstat','mmap','munmap','clock_gettime','CreateFileW',
            'CreateFileMappingW','MapViewOfFile','UnmapViewOfFile','CloseHandle',
            'QueryPerformanceCounter','QueryPerformanceFrequency'}


def strip(source):
    """Blank comments/literals without moving source offsets or line numbers."""
    out = list(source);i = 0
    while i < len(source):
        if source.startswith('/*', i):
            end = source.find('*/', i+2)
            if end < 0:raise ValueError('Unterminated block comment')
            end += 2
        elif source.startswith('//', i):
            end = source.find('\n', i)
            if end < 0:end = len(source)
        elif source[i] in "\"'":
            quote = source[i];end = i+1
            while end < len(source) and source[end] != quote:
                end += 2 if source[end] == '\\' else 1
            if end >= len(source):raise ValueError('Unterminated literal')
            end += 1
        else:
            i += 1;continue
        for k in range(i, end):
            if out[k] != '\n':out[k] = ' '
        i = end
    return ''.join(out)


def match(text, start):
    depth = 0
    for i in range(start,len(text)):
        if text[i] == '{':depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:return i+1
    raise ValueError('Unbalanced function body')


def functions(text):
    result = {}
    pattern = r'^[ \t]*[A-Za-z_][\w \t\*]*?\b(ifn_\w+)\s*\([^;{}]*\)\s*\{'
    for m in re.finditer(pattern,text,re.M):
        start = m.end()-1
        result[m[1]] = text[start:match(text,start)]
    return result


def calls(text):
    return set(re.findall(r'\b([A-Za-z_]\w*)\s*\(',text))


def path_to(graph, root, targets):
    pending = deque([(root,[root])]);seen = set()
    while pending:
        name,path = pending.popleft()
        if name in seen:continue
        seen.add(name)
        if name in targets:return path
        pending.extend((c,path+[c]) for c in sorted(graph.get(name,())))
    return None


def model_edges(root):
    """Check direct includes, including inactive branches, without a CUDA SDK."""
    # A model adapter must be able to use opaque requests without importing
    # a native session layout, tokenizer, or model-specific extension.
    for path, allowed in (('src/infer/infer_executor.h', {'ifn_infer.h', 'stdbool.h'}),
                          ('src/model/vision_geometry.h', {'internal.h'}),
                          ('src/model/vision_input.c', {'vision_input.h', 'internal.h', 'string.h'}),
                          ('src/engine/vision_features.h', {'vision_geometry.h', 'vision_input.h'}),
                          ('src/engine/vision_features.c', {'vision_features.h', 'string.h'}),
                          ('src/infer/infer_vision_input.h', {'infer_handles.h', 'ifn_infer_vision.h',
                                                             'vision_input.h', 'vision_geometry.h'}),
                          ('src/infer/infer_vision_input.c', {'infer_vision_input.h'}),
                          ('src/infer/infer_handles.h', {'infer_executor.h', 'ifn_infer_batch.h',
                                                      'stdatomic.h', 'string.h'}),
                          ('src/infer/infer_lifecycle.h', {'infer_handles.h'}),
                          ('test/synthetic_provider.c', {'synthetic_provider.h', 'synthetic_executor.h',
                                                         'infer_lifecycle.h'}),
                          ('test/synthetic_executor.h', {'infer_executor.h'}),
                          ('test/synthetic_executor.c', {'synthetic_executor.h'}),
                          ('test/synthetic_provider.h', {'ifn_infer.h'}),
                          ('test/architecture_conformance.c', {'synthetic_provider.h', 'stdio.h',
                                                               'stdlib.h', 'stdbool.h'})):
        file = root / path
        if file.is_file():
            for name in re.findall(r'^\s*#\s*include\s*[<"]([^>"\n]+)', file.read_text(), re.M):
                if name not in allowed:
                    yield f'{path}: forbidden executor dependency on {name}'
    for directory in ('src', 'cuda', 'experimental/small'):
        for file in sorted((root / directory).rglob('*')):
            if directory == 'experimental/small' and file.suffix == '.sh':
                if re.search(r'(?<![\w-])(?:test|docs)/', file.read_text()):
                    yield f'{file.relative_to(root)}: pilot build depends on qualification inputs'
            if file.suffix not in ('.h', '.c', '.cu', '.cuh', '.hpp', '.inc'):
                continue
            path = file.relative_to(root)
            forbidden = {'test', 'docs'}
            if path.parent == Path('src/engine') and path.name != 'device_cuda.c':
                source = strip(file.read_text())
                if re.search(r'\bweights\s*->\s*(backend\b|config\s*\.\s*device\b)', source):
                    yield f'{path}: use the bound session device'
                if re.search(r'\bifn_cuda_(?:event_\w+|stream_sync|malloc_host_pinned|free_host)\s*\(', source):
                    yield f'{path}: use device callbacks for completion and pinned memory'
            if path.name in ('expert_storage.h', 'tensor_binding.h', 'safetensors.c'):
                forbidden.update(('model', 'mini', 'small', 'engine', 'cuda', 'infer', 'inkling.h'))
            if path.name in ('device_backend.h', 'device_cuda.h', 'device_cuda.c'):
                forbidden.update(('model', 'mini', 'small', 'infer', 'weights_internal.h',
                                  'checked_cuda.h', 'engine_internal.h', 'ifn_weights.h',
                                  'ifn_engine.h', 'inkling.h'))
            if path.name == 'weights_internal.h':
                forbidden.update(('checked_cuda.h', 'device_cuda.h'))
            if path.name == 'engine_vision_patch.h':
                forbidden.add('weights_internal.h')
            shared_cpu = path.parent == Path('src/cpu') and path.stem in {
                'attention', 'operators', 'weights', 'weight_decode', 'mxfp4', 'mxfp8_encode', 'simd', 'neon', 'avx2'}
            if shared_cpu:
                forbidden.update(('model', 'mini', 'small', 'engine', 'infer',
                                  'decoder.h', 'small_attention.h', 'forward.h', 'inkling.h'))
                if path.stem != 'attention':
                    forbidden.add('attention.h')
            if path.parent == Path('src/cpu') and path.stem.startswith('decoder'):
                forbidden.update(('small', 'small_attention.h'))
            if path == Path('src/cpu/small_attention.h'):
                forbidden.update(('mini', 'decoder.h', 'forward.h'))
            if 'quant' in path.parts or path.name in ('quant_blocks.h', 'state_layout.h'):
                forbidden.update(('model', 'mini', 'small', 'serving', 'cuda', 'engine', 'infer'))
            if path.parent in (Path('cuda'), Path('src/cuda')):
                forbidden.add('nemochonk')
                if path.stem in ('ordered_math', 'ordered_bf16', 'ordered_mx', 'ordered_gdp', 'ordered_sparse',
                                 'ordered_route', 'ordered_expert', 'ordered_residual', 'checked_residual',
                                 'ordered_scaled', 'checked_scaled'):
                    forbidden.update(('model', 'mini', 'small', 'infer', 'inkling.h'))
            nano_model = path.parts[:3] == ('src', 'model', 'nemochonk')
            if 'nemochonk' in path.parts:
                forbidden.update(('mini', 'small', 'cuda', 'checked_cuda.h', 'device_cuda.h', 'inkling.h'))
                if path.parts[1] == 'cpu':
                    forbidden.update(('infer', 'engine'))
                if nano_model:
                    forbidden.update(('engine', 'cpu', 'infer'))
            if shared_cpu or path.name in ('quant_blocks.h', 'tensor_binding.h', 'safetensors.c'):
                forbidden.add('nemochonk')
            if 'mini' in path.parts or path.name.startswith('mini_'):
                forbidden.add('small')
            if 'small' in path.parts:
                forbidden.add('mini')
            if 'serving' not in path.parts:
                forbidden.add('serving')
            for name in re.findall(r'^\s*#\s*include\s*[<"]([^>"\n]+)', file.read_text(), re.M):
                hardware = nano_model and Path(name).name.startswith(('cuda', 'cublas', 'cudnn'))
                if hardware or forbidden.intersection(Path(name).parts) or (
                        'mini' in forbidden and Path(name).name.startswith('mini_')):
                    yield f'{path}: forbidden dependency on {name}'


def audit(root):
    graph = {};findings = list(model_edges(root));files = sorted(p for p in (root/'src').rglob('*.c') if 'serving' not in p.relative_to(root/'src').parts)
    if not files:raise ValueError('No canonical C source files')
    for file in files:
        text = strip(file.read_text(encoding='utf-8'))
        for name,body in functions(text).items():
            # POSIX/Windows definitions are mutually exclusive; check both branches.
            graph.setdefault(name,set()).update(calls(body))
        if file.name not in ('host_posix.c','host_win.c'):
            for m in re.finditer(r'\b('+'|'.join(sorted(OS_CALLS))+r')\s*\(',text):
                findings.append(f'{file.relative_to(root)}:{text.count(chr(10),0,m.start())+1}: OS primitive outside platform layer: {m[1]}')
    # Providers may share the public inference contract, but backend-private
    # headers and entry points belong to their respective implementation.
    backend_paths = {
        'cpu': ('src/cpu', 'src/infer/cpu'),
        'cuda': ('src/cuda', 'cuda', 'src/engine', 'src/infer', 'experimental/small/cuda'),
    }
    for backend, paths in backend_paths.items():
        opposite = 'cuda' if backend == 'cpu' else 'cpu'
        for path in paths:
            for file in sorted((root / path).rglob('*')):
                if file.suffix not in ('.c', '.h', '.cpp', '.hpp', '.cu', '.cuh'):
                    continue
                if backend == 'cuda' and 'cpu' in file.relative_to(root).parts:
                    continue
                text = file.read_text(encoding='utf-8')
                headers = re.findall(r'^\s*#\s*include\s*[<"]([^>"\n]+)', text, re.M)
                private = [h for h in headers if opposite in Path(h).parts or
                           (backend == 'cpu' and Path(h).name.startswith(('cuda', 'cublas')))]
                prefixes = ('ifn_cuda_', 'ifn_launch_', 'cuda', 'cublas') if backend == 'cpu' else ('ifn_cpu_',)
                cross_calls = sorted(c for c in calls(strip(text)) if c.startswith(prefixes))
                if private or cross_calls:
                    findings.append(f'{file.relative_to(root)}: {backend} backend depends on '
                                    f'{opposite}: {", ".join(private + cross_calls)}')
    hardware_calls = {c for callees in graph.values() for c in callees
                      if c.startswith(('ifn_cuda_', 'ifn_launch_', 'cuda', 'cublas'))}
    for name in sorted(CONTROL_ROOTS):
        if name not in graph:
            findings.append('Missing audited control root: '+name);continue
        path = path_to(graph,name,BLOCKING | hardware_calls)
        if path:findings.append('Control path may allocate, block or terminate: '+' -> '.join(path))
    headers = sorted((root/'include').glob('*.h'))
    if not headers:findings.append('Missing public headers')
    for file in headers:
        # Includes need their literal text; match directives only, not comments.
        text = re.sub(r'/\*.*?\*/|//[^\n]*','',file.read_text(encoding='utf-8'),flags=re.S)
        for m in re.finditer(r'^\s*#\s*include\s*[<"](windows\.h|cuda[^>"\n]*|pthread\.h|dlfcn\.h|sys/[^>"\n]*)[>"]',text,re.M):
            findings.append(f'{file.relative_to(root)}: platform SDK leaked into public API: {m[1]}')
    return findings,len(files),len(graph)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    try:findings,files,functions_count=audit(args.root)
    except (ValueError,OSError) as error:parser.exit(1,str(error)+'\n')
    if findings:parser.exit(1,'\n'.join(findings)+'\n')
    print(f'{files} C modules, {functions_count} lexical functions and {len(CONTROL_ROOTS)} control roots checked; platform boundaries intact')

if __name__=='__main__':main()
