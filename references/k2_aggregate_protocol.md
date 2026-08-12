# K2 six-condition aggregate protocol

Status: implementation protocol; no scientific aggregate exists until six eligible CUDA runs complete.

Canonical source config SHA-256:
`eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26`

## Input admission

The aggregate accepts exactly one independently verified confirmatory run for each ordered noise scale:

`(0.0, 0.01, 0.03, 0.1, 0.3, 1.0)`

Every source must have the exact canonical confirmatory config, `run_kind="confirmatory"`, `eligible_for_confirmatory_aggregate=true`, and `supports_claim_verdict=false`. Smoke runs, partials, failures, unexpected files, nonfinite evidence, and unverifiable runs are rejected.

All six sources must share the same clean Git identity, canonical config and pinned-source provenance, harness hashes, initial model-state hash, complete `data_manifest`, and ordered held-out identities. The complete manifest comparison includes final test-batch indices and the split rule.

The source schema does not prove fresh-process execution or expose a global retry ledger. The aggregate therefore records that invariant as unverified and requires the caller to supply exactly one uniquely identified verified success per sigma under a predeclared metric-independent retry-selection rule.

## Paired evidence

For each source, the aggregate recomputes mean Euclidean position error from the saved generated coordinates and truth over the 50 continuation points. It does not trust only the saved per-trajectory error vector or summary scalar.

The persisted paired matrix is trajectory-major `float64`, shape `(1000, 6)`:

`E[i, j] = mean 50-step position error for held-out trajectory i at noise scale j`.

The random-500 released-code comparator is excluded from the aggregate.

## Bootstrap convention

The sealed JSON specifies 10,000 paired percentile replicates, seed 8497, resample size 1,000, and NumPy linear quantiles, but does not name an RNG family. This implementation pins:

`numpy.random.Generator(numpy.random.PCG64(8497))`.

One replicate-major stream of shape `(10000, 1000)` is drawn with replacement. The same index row is applied to all six columns. The producer may consume the stream in contiguous batches to limit memory; the verifier regenerates it in one call. Both persist or recompute the SHA-256 of the exact C-order `int64` index bytes.

For each noise scale, report the point mean and the `[0.025, 0.975]` linear percentile interval. For every replicate, exact tied minima split one unit of probability mass equally. Optimum frequencies and the complete exact-tie observed optimum set are descriptive only.

## Fixed primary decision

The primary scale is fixed before looking at results: `sigma=0.1`. Comparators are `sigma=0` and `sigma=1`. There is no multiplicity adjustment.

For each comparator:

- difference = `mean(error_0.1) - mean(error_comparator)`;
- relative reduction = `1 - mean(error_0.1) / mean(error_comparator)`;
- both intervals are paired linear percentile intervals from the same bootstrap rows.

Support requires, against both comparators:

- upper difference-CI endpoint `< 0`; and
- lower relative-reduction-CI endpoint `> 0.10`.

Refutation uses a conservative confidence-backed interpretation. Against either comparator, refute if:

- point difference is positive and lower difference-CI endpoint `> 0`; or
- upper relative-reduction-CI endpoint `< -0.10`.

Every threshold is strict. Equality, undefined relative reduction, missing/failed sources, or any other finite result is inconclusive. No epsilon is introduced for a nonpositive comparator mean.

## Artifact and replay

The transactional aggregate bundle contains canonical config bytes, `aggregate.npz`, `summary.json`, and `artifacts.json`. The NPZ contains only fixed-name numeric arrays and is loaded with `allow_pickle=false`. Before removing the incomplete marker, the producer invokes the independent verifier against the still-hidden partial bundle using the already bracketed source snapshots. The verifier re-reads the marker, manifest, and every artifact after replay and requires byte equality with its initial snapshot. Promotion uses an operating-system atomic no-replace rename; any replay failure, concurrent artifact change, or late destination identity leaves the final path absent and preserves a marked failure directory.

The verifier:

1. re-verifies all six source bundles;
2. brackets each source snapshot with verification and final digest checks;
3. recomputes the trajectory-major error matrix from generated coordinates and truth;
4. regenerates the PCG64 index stream and digest;
5. recomputes bootstrap means, intervals, tie mass, comparisons, and verdict;
6. checks exact aggregate schemas, dtypes, shapes, finiteness, file sizes, SHA-256 digests, clean Git identity, and harness hashes.

A malformed or partial aggregate cannot carry a scientific verdict.
