# Native long-context tools and Pi qualification — 2026-11-30

Executed on core-1's otherwise idle RTX PRO 6000 Blackwell Max-Q, using
Inkling 2 Mini, AR decoding and the existing native provider. Kernels, sampling,
goldens and production input limits were unchanged. The companion JSON records
source revisions, executable/model hashes, individual results and receipt hashes.

## Executed native HTTP matrix

All **6 conversations / 24 requests passed**: collected and streaming responses
at each of 8K, 16K and 32K. Each conversation retained two complete tool/result/
answer cycles. Actual prompt ranges were 8,179–8,343, 16,400–16,564 and
32,783–32,947 tokens. Counts matched the public tool template/tokenizer on every
request. Exact tool names, arguments, identities, results, answers and finishes
passed independent checks. Request wall times ranged approximately 1.02–3.87 s.

The server retired all 24 admitted jobs successfully, with zero incomplete,
aborted, rejected or output-limited generations and zero retained jobs/responses.
It used an isolated authenticated paired `--serve` installation, 65,536-token
session capacity, 1,024 output tokens, temperature zero and no prefix reuse.

## Executed real Pi 0.73.1 workflow

Both **8K+ and 16K+ cases passed**, six HTTP requests total. The real SDK read
tool read each immutable synthetic record file once; the agent answered, persisted
and reopened its session, then returned both embedded values as valid JSON without
rereading. No retries, compaction, extra tools or extensions were enabled.

| Case | Initial prompt | After full read | After reopening |
|---|---:|---:|---:|
| 8K+ | 765 | 9,732 | 9,779 |
| 16K+ | 765 | 18,534 | 18,581 |

An independent Python grader verified file contents, exact answers, complete tool
results, call correlation, unchanged saved/outgoing history, unique HTTP request
IDs and native usage against the public tokenizer/template counter. Client
assertions alone were insufficient. Pi and its three companion packages were
0.73.1; the actual controller Node executable was **v23.6.1**, fingerprinted in the
receipt. A fresh external installation used `npm install --ignore-scripts`; its
lockfile checksum is recorded. Filesystem/network restrictions remained enabled.

## Validation and retained failures

Host, installed C/C++ consumers, extracted release, lint/audits, ASan/UBSan and
modular/amalgamated fuzz checks passed. CPU regressions cover malformed calls and
streams, argument/identity errors, usage mismatch, lost history, truncated reads,
hidden retries and fabricated success. Native prefill cancellation is qualified
separately in `prefill-cancellation-2026-11-30.md`.

Two setup failures remain in external receipts: the first HTTP attempt used the
legacy CLI, which rejected tools before generation; the launch helper was corrected
to the existing paired `--serve` contract and regression-tested. The first Pi
attempt used a pre-existing incomplete dependency directory and made no HTTP
requests. A fresh pinned installation resolved that setup failure. Frozen tasks,
budgets and expected answers were not changed to improve results.

Receipts: `/Users/mark/artalis.io/data/ifn-long-tools-20261130` on the controller,
and `/data/scratch/ifn-long-tools-20261130` on core-1. Raw synthetic histories and
private API-key files stay outside Git. Both owned servers and the relay stopped;
the selected GPU returned to 2 MiB, and the untouched second GPU remained 26 MiB.

These results qualify these specific AR tool and read/reopen workloads. They do
not establish arbitrary coding quality, all context sizes, speculative tool
decoding, other GPUs or exact cancellation phase over HTTP.
