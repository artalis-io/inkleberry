# Experimental Small provider preflight

P0 of the [provider plan](../../design/inkling2-small-provider.md) uses the
experimental Small research path merged in
`582e5bdde1a6128999b1a7f67822b771b441894d`. It adds no installed API.
The model validator and the budget calculator are independent private C11
components. Neither enrolls a device or authorizes a future model load.

## Reproduce

From a clean source checkout on Linux x86-64 with CUDA 13.5, GCC, GNU patch
and Python 3 for build and research tools, run

```sh
make -j4 small-admission-check small-preflight IFN_SMALL_OMP=-fopenmp
MODEL=/data/models/safetensors/inkling-2-small-885d78bfca61
OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= /usr/bin/time -v nice -n 15 .build/small-preflight "$MODEL"
bash test/inkling2_small_build.sh oracle
(cd oracle && sha256sum -c SHA256SUMS)
```

Omit IFN_SMALL_OMP for a serial scan. Use a new build directory when changing
OpenMP flags. The executable needs no Python interpreter. It reads pinned
config, index, tokenizer and chat template bytes before opening the shards.
The SHA-256 manifest comes from tools/inkling2_small_reference.json plus
the template digest pinned from the installed snapshot in
tools/small_checkpoint_pins.py. The index and shards must match the reviewed
snapshot exactly. The parser also checks tensor extents and payload coverage.
Keep storage immutable throughout verification and use. The later executor
must verify the mappings it consumes. Template identity alone establishes
nothing about chat formatting.

The build script records the flags and historical source transformations for
the research controls and both accelerated variants. Generated inputs stay
in the new output directory. Output hashes identify local builds and can
vary by path. With an exclusive GPU reservation and the existing PR 159
fixture set, run the numerical gate from the source directory with

```sh
export CUDA_ROOT=/usr/local/cuda-13.5 INKLEBERRY_TEST_GPU_UUID="$RESERVED_UUID"
bash test/inkling2_small_contract.sh oracle "$MODEL" "$VERIFIED_IDENTITY" \
    "$LONG8192_CAPTURE" "$SPLIT_CAPTURE" "$CODE_GENERATION" "$HELD_GENERATION" \
    gate "$GPU_LOCK"
```

## Resource accounting

The calculator models a single wide-history lane on a 24/24 split. Each
stage reserves FP32 K/V at every position through 32,768 and six convolution
history slots. At 8,192 positions K/V costs 1,536 MiB **per GPU**. Attention
scratch grows with context. Device 0 owns NVFP4 layers only. Device 1 owns
16 NVFP4 and eight MXFP8 layers. Each present type requires room for at least
one eight-expert route. Slot payloads cost 17,915,904 and 32,845,824 bytes
respectively. Wider dispatch must independently size its active working set.

Full host expert backing costs 376,090,779,648 bytes including per-expert
NVFP4 scales. Account for shared denominators in fixed storage. Pinned
staging counts once against host and separately against the pin limit.
Mapped file extents are reported separately. Callers must provide conservative
byte ceilings for fixed storage, workspaces, transient copies, alignment and
vendor overhead. Actual load peaks still need P1 validation.

A serialized owner claims host, pinned, GPU 0 and GPU 1 budgets as one
transaction and releases them in reverse order. The admission fixture injects
claim failure at each step, including the pin sublimit. These are accounting
tests. CUDA allocation, OS pinning failure and device teardown still require
live fault tests. File tests exercise allocator failure, malformed extents with
a matching digest, byte corruption, truncation and missing files.

## Evidence on core-1, 2026-12-18

| Check | Result |
| --- | --- |
| Native scan, 16 threads | 24 shards, 1,770 tensors, 390,056,654,720 mapped bytes, 390,056,448,320 payload bytes. 97.71 s and 227,173,256 KiB peak RSS including mapped pages |
| Rebuilt sm_120a controls and accelerated variants | Contract passed. Both accelerated reports matched the approved results apart from library hashes |
| Held-plain on two RTX PRO 6000 GPUs | Seven 8,192-input, 512-output requests matched saved tokens, logits hashes and expert selections. No swap. Warm ordinary decode 3,066 steps divided by elapsed decode time across the last six requests gave 39.33 tok/s |
| Focused host tests | Passed on Linux and macOS including ASan and UBSan with GCC and Homebrew LLVM respectively. Apple Clang 17 ASan stalled during runtime initialization |

The replay used the existing Python research driver with rebuilt native
libraries. The first token comes from prefill. This checks one workload
against the previous oracle. A persistent native provider, the 21,800-token
rotation and fresh Mini GPU performance comparisons remain outside this run.

Raw files on core-1 under
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400/`
include `pr159-audit/p0-native/{verified.json,time.log,oracle/SHA256SUMS,gate}`
and `p0-replay/{replay.sh,session.log,Held-plain.log}`. The replay script is
specific to the reserved machine and archived fixtures.
