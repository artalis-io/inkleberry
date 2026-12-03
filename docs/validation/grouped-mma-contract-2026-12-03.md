# Explicit grouped-MMA contract — 3 December 2026

The approved [profile contract](../design/numerical-execution-profiles.md) separates
legacy compatibility from grouped-MMA numerical/task/isolation qualification.
Cross-profile exact greedy agreement is no longer the MMA promotion oracle.
Legacy goldens and performance remain unchanged.

## Internal qualification implementation

The native `--mma-profile` mode pins physical width two and dense/controller/LM
MMA execution. It first generates each request independently with a masked padding
row, retaining those MMA tokens as that request's profile-local oracle. This is
not a replay of singleton-generated history. It then checks ten ordinary measured
repetitions after warmup, alternating physical lane positions, masks each peer,
and returns to padded-solo execution in the opposite physical row. The LM head
also uses the permuted physical row, rather than silently retaining a logical
lane's original head position. All grouped operations keep width two until drain;
per-lane stateful operations retain private histories.

Legacy tokens are saved separately before these experiments and replayed after
each cohort. The ordinary exact-token compatibility runner is unchanged. No
provider, serving or production dispatch is modified.

`analyze_mma_profile` independently checks complete receipt framing, actual profile,
width and dispatch, solo baseline construction, every emitted token under
collocation/permutation/masking and the expected schedule. A zero native exit is
required, including cleanup and six legacy replays. A complete campaign contains 51 pair
trials, six independent MMA baselines and six legacy replays. The resulting
receipt always says `promotion_ready: false`: this isolated campaign cannot
substitute for numerical, held-out task or combined-throughput qualification.

## Executed and pending validation

- Native ordinary/exact host-client compilation, focused layout/receipt/runner
  regressions and lint passed locally.
- Three new receipt regressions pass: valid isolation remains non-promoting;
  legacy/width/dispatch substitution is rejected; occupancy-dependent token
  corruption, invalid padding and incomplete/failed campaigns are rejected.
- Source-package generation passed.
- The first guarded RTX attempt built the client, then refused execution because
  vLLM occupied both GPUs (about 72,716 MiB per card). No inference test was
  executed, and no service was stopped or reconfigured.
- GPU numerical/isolation results for this mode, wider widths, independent task
  evaluations and >10% matched combined-path throughput remain **pending**.
  The earlier projection measurements and rejected exact-arithmetic candidate in
  PR #82 remain historical evidence, not qualification of this new mode.

After an approved GPU is idle, run:

```sh
python3 tools/run_batch2.py "$MODEL" --gpu "$INKLEBERRY_TEST_GPU_UUID" \
  --mode mma-profile --out "$EVIDENCE/mma-profile"
```

Use a new evidence directory: failed/refused attempts remain untouched. Existing
reference, quality and serving tools must retain their own scopes; a profile-local
96-token smoke campaign does not establish sufficient output budget for reasoning
or coding evaluations. Those longer held-out tests are a separate required gate.
