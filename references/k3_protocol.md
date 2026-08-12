# K3 context-length crossover protocol

Status: implementation protocol; no scientific K3 verdict exists until all seven
confirmatory CUDA runs complete, every source bundle is independently verified,
and the crossover decision below is evaluated against the sealed evidence.

Canonical source config: `configs/k3_context.json`
**Canonical config SHA-256:** `387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e`

This document is the single source of truth for what K3 claims, how the seven
runs are executed and verified, and the exact decision rule that converts probe
evidence into a verdict. It is written before any confirmatory run so that no
rule can be tuned to a result.

---

## 1. Claim and paper scope

**Claim (Section 4, Figure 6).** Context length selects the learned world
model. A short context (block size 2) induces a **Newtonian** representation:
linear probes recover gravitational-force quantities at high R² (paper reports
≈ 0.999). A long context (block size 100) induces a **Keplerian**
representation: linear probes recover orbital-geometry parameters at high R²
(paper reports ≈ 0.998). Between these endpoints there is a **phase
transition** (Figure 6c): Newtonian probe quality falls as context grows,
Keplerian probe quality rises.

**Claim-bearing target.** The crossover in probe quality between the Newtonian
endpoint (block size 2) and the Keplerian endpoint (block size 100), together
with the monotone-ish transition across the swept block sizes
`{1, 2, 5, 10, 20, 50, 100}`.

**Not claimed.**

- Exact reproduction of the paper's scalar R² values. The paper's numbers are
  descriptive anchors (≈ 0.999, ≈ 0.998, ≈ 0.9), not acceptance thresholds.
- Figure 6(d) as a claim. The mean-distance-error-by-context-length panel is
  recorded as a diagnostic only; it is not part of the verdict.
- Training-seed generality. All results are conditional on seed 1 and the
  pinned `data_cv` realization, exactly as with K2.
- Any causal/mechanistic interpretation beyond "linear probes recover these
  quantities from these activations."

## 2. Endpoint selection (predeclared, before results)

The confirmatory grid is the seven block sizes `{1, 2, 5, 10, 20, 50, 100}`.
The **claim-relevant endpoints** are fixed now, not after seeing data:

- **Newtonian endpoint = block size 2.** This is the smallest block size for
  which the paper names a force-probe value (R² ≈ 0.999) and is the smallest
  context at which a Newtonian (second-order) readout is mechanistically
  meaningful. Block size 1 is trained as part of the transition grid but is
  **not** the Newtonian endpoint.
- **Keplerian endpoint = block size 100.** This is the largest block size and
  the one for which the paper names a geometry-probe value (R² ≈ 0.998).

Block sizes `{1, 5, 10, 20, 50}` form the transition curve. They are required
for the crossover-shape assessment (Section 7) but are not decision endpoints.

## 3. Sealed data provenance (`data_cv`)

K3 trains on an external dataset that the upstream repository does **not**
ship; it must be generated. This is K3's principal new provenance surface and
is sealed as follows.

1. **Generator.** `generate_kepler_cv.py` from the pinned upstream commit. It
   draws 20,000 Kepler trajectories with legacy NumPy `RandomState` seeded
   `seed = 1` plus a per-chunk offset (`seed + chunk_seed_offset`), integrates
   the two-body ODE with `scipy.integrate.solve_ivp`, and writes chunked
   `trajectories_chunk_*.pt`, `orbital_params_chunk_*.py`,
   `euler_error_chunk_*.pt`, and `metadata.pt`. Euler-error arrays are retained
   as generator diagnostics but are not claim inputs.
2. **Regenerate, never trust a download.** The output parent must already exist;
   the harness resolves it once, pins its directory identity with an open file
   descriptor, and uses descriptor-relative existence checks, partial creation,
   `fsync`, and no-replace rename throughout publication. The new partial is
   immediately opened and identity-checked; generation, semantic reload,
   manifest writing, and file/directory `fsync` run with the process working
   directory anchored to that open partial under a process-wide lock. The
   original working directory is restored by descriptor. The harness never
   recursively creates the output hierarchy. It authenticates the pinned
   generator, generates into the unique sibling partial, records the SHA-256 of
   every produced file and the dataset's aggregate manifest hash, semantically
   reloads those authenticated bytes, and only then publishes the containing
   directory with a kernel atomic no-replace rename. Failed preparation or
   publication preserves the partial directory for inspection; rollback after a
   post-publication parent-`fsync` failure is itself parent-`fsync`ed before the
   harness claims durable preservation. The published `dataset_manifest.json`
   and `preparation.json` seal dataset and source provenance.
3. **Pin.** The dataset manifest hash is embedded in the sealed run evidence.
   Every confirmatory run must load a `data_cv` whose manifest hash equals the
   pinned value. Any mismatch aborts the run before training.
4. **Split.** The released code splits the loaded trajectories 50/50 into
   train/test by index order (`[:N//2]`, `[N//2:]`). With 10,000 trajectories
   requested it loads 20,000 and takes the first 10,000 as train and the next
   10,000 as test. This exact split rule is part of the sealed protocol and is
   recorded in each run's `data_manifest`.

## 4. Sealed training protocol (per block size)

Each of the seven block sizes is trained independently in a fresh process on a
single-use GPU container. All share the sealed hyperparameters from
`configs/k3_context.json`:

- `num_trajectories = 10000` (so 20,000 loaded, 10,000 train / 10,000 test);
- `noise_scale = 0.1`;
- `n_layer = 2`, `n_head = 1`, `n_embd = 32`;
- `n_steps = 20001` (inclusive updates);
- `lr = 0.001`;
- `prob_freq = 100`;
- `loss_mask = "all"`;
- `seed = 1`;
- `batch_size = 128` **in the config**, with the released-code scaling
  `effective_batch_size = batch_size * 100 // block_size` applied inside the
  runner. This yields, per block size `{1,2,5,10,20,50,100}`, effective batch
  sizes `{12800, 6400, 2560, 1280, 640, 256, 128}`. The scaling is part of the
  sealed protocol and is recorded in each run's provenance.

Shared invariants across all seven runs:

- identical pinned `data_cv` manifest hash;
- identical clean Git identity and harness hashes (as with K2/K4);
- identical initial data identities and split rule.

Unlike K2 there is **no shared initial model-state hash requirement across
block sizes**, because model shape depends on block size. Instead each run
records its own initial model-state hash, and the verifier recomputes it.

## 5. Probe evidence (the new subsystem)

Probes are evaluated on a sampled set of training trajectories at every
`prob_freq` boundary during training, and at the final step. Two families are
computed.

### 5.1 Newtonian (force) probes

Targets (released `probe_targets`): `F_magnitude`, `F_direction_x`,
`F_direction_y`, `Fx`, `Fy`, `r`, `inv_r`, `r_squared`, `inv_r_squared`,
`inv_r_cubed`, `x`, `y`.

The **claim-relevant Newtonian targets** are predeclared as
`{F_magnitude, Fx, Fy}` (matching `configs/k3_context.json`). The remaining
force-related quantities are diagnostics.

### 5.2 Keplerian (geometry) probes

Targets (released `probe_targets`): `e`, `a`, `b`, `c`, `average_radius`,
`LRL_x`, `LRL_y`, `LRL_magnitude`, `LRL_angle`, `n_x`, `n_y`, `1/a`, `1/a^2`,
`1/b`, `1/b^2`.

The **claim-relevant Keplerian targets** are predeclared as
`{a, b, LRL_x, LRL_y}` (semi-major axis, semi-minor axis, LRL components;
matching `configs/k3_context.json`). The rest are diagnostics.

### 5.3 Two probe schemes, both recorded

- **Paper-style (in-sample / resubstitution).** Linear `LinearRegression` probe
  fit and scored on the *same* activations, matching the released code. These
  values are explicitly labelled `in_sample_r2` and are the values comparable
  to the paper's Figure 6.
- **Independent-split (held-out).** Probe fit on training-trajectory
  activations and scored on held-out trajectory/orbital identities. Recorded
  separately as `held_out_r2`. The held-out split reuses the paper-style
  sequence-row sample-index vector against the equally sized test sequence
  table. This preserves disjoint global orbital identities without consuming
  another global RNG draw; any unequal train/test sequence-table size is a
  protocol error.

For each target the released code reports both an all-positions R² (`r2`) and
a last-state R² (`r2_last`). Both are persisted. The claim uses the
**last-state** values (`r2_last`): the released Figure 6 notebook sets
`postfix = '_last'` for every probe plot including the phase-transition panel,
so last-state is the paper-comparable statistic. All-positions values are
diagnostic.

Confirmatory probe construction accepts only a loader-authenticated `K3Dataset`
handle; loose trajectory and orbital-parameter arrays are smoke-only. Chopped
sequence tensors and their identity/start mappings carry a preparation-issued
content capability and are re-authenticated before training or probing. Both
training and the probe callback use private byte-identical snapshots after that
boundary, including copied orbital-parameter rows, so caller mutation after
validation cannot alter the executed update stream or persisted evidence.

### 5.4 Layer reduction

Probes run at every hooked activation site (attention output, after attention
merge, MLP output, after MLP merge, MLP hidden, input embed, after positional
embedding, after final LayerNorm).

For the **paper-style scheme**, each claim-relevant target's summary is the
maximum `in_sample_r2_last` across all hooked sites, matching the released
Figure 6 code. The crossover family score is the mean of those best-layer
target values — exactly the paper's Figure 6c construction
(`Newton_score = mean(F_magnitude, Fx, Fy)`, `Kepler_score = mean(a, b, LRL_x,
LRL_y)`). This is the only layer reduction consumed by the primary decision
rule.

For the **held-out scheme**, the layer is selected separately for each target
using the maximum **training-split** `r2_last`; `held_out_r2_last` is then
reported at that fixed layer. Held-out scores never choose their own layer, so
the secondary report has no held-out-score selection optimism. It remains
secondary and non-verdict-bearing. Exact ties are broken by the first tied
site in canonical `hook_inventory` order, and the complete ordered set of tied
sites is persisted.

The minimum across targets is recorded as a conservative diagnostic. All-layer
training and held-out values, selected layer names, and selection scores are
persisted.

## 6. Per-run evidence bundle

Each block-size run promotes a single verified bundle containing at least:

- `config.json` — the sealed per-run config and provenance;
- `summary.json` — run-level summary incl. final paper-style per-target
  best-layer R² tables, held-out per-target train-selected-layer R² tables, and
  the run's data manifest hash;
- `evidence.npz` — full probe time series: for every hooked site, target,
  scheme, and `prob_freq` step, the R² value, exact sample indices, orbital
  identities, start-position mappings, and diagnostic sample vectors; plus
  final-step raw activations, target arrays, and per-target layer-wise R²
  arrays. Historical raw activations are not retained and historical curves
  remain descriptive producer evidence.

**Pre-result execution note.** Non-final historical checkpoints may fit all
probe targets for one layer in a single multi-output
`sklearn.linear_model.LinearRegression` solve instead of repeating the same
design-matrix factorization once per target. The estimator, inputs, targets,
R² definitions, sample/RNG schedule, and output schema remain unchanged, and
an overdetermined differential fixture must match the released single-target
path within `rtol = 1e-10`, `atol = 1e-6`. The final checkpoint must still use
the released single-target fitting path and pass the independent final replay
at its existing `rtol = atol = 1e-10`; only that replayed final checkpoint may
feed the K3 summary and verdict. This note was added after a non-verdict runtime
profile and before any successful confirmatory K3 evidence existed.
- `checkpoint.pt` — final model state, loadable only with
  `torch.load(..., weights_only=True)`;
- `diagnostic.png` — probe-curve figure;
- `artifacts.json` — the bundle manifest (entry set, byte counts, SHA-256).

As with K2/K4, a hidden partial self-verifies before promotion; promotion is
atomic; the persisted copy is re-verified after promotion.

## 7. Crossover decision rule (predeclared)

K3 has **no bootstrap inferential layer**. The verdict is a deterministic
comparison of the sealed per-block-size best-layer probe values. Let:

- `N(b)` = Newtonian support at block size `b`, defined as the **mean** of the
  best-layer `r2_last` over the claim-relevant Newtonian targets
  `{F_magnitude, Fx, Fy}` under the **in-sample** scheme (the paper's Figure 6c
  `Newton_score`).
- `K(b)` = Keplerian support at block size `b`, defined as the **mean** of the
  best-layer `r2_last` over the claim-relevant Keplerian targets
  `{a, b, LRL_x, LRL_y}` under the **in-sample** scheme (the paper's Figure 6c
  `Kepler_score`).

The per-target best-layer values feeding each mean, the per-target minima, and
the full all-layer tables are persisted as diagnostics. Using the paper's mean
family score keeps the verdict directly comparable to Figure 6c; the
secondary per-target minimum guards against a crossover carried by one strong
probe while the others collapse, and is reported alongside.

### 7.1 Quality bar

A representation is "present" only if its family score clears a predeclared
quality bar. The paper anchors are ≈ 0.999 (Newtonian) and ≈ 0.998
(Keplerian); the diagnostic low end is ≈ 0.9. The bar is fixed at:

- **HIGH = 0.90.** A family score ≥ 0.90 means the representation is
  materially present. This matches the paper's own "partially captures (R² ≈
  0.9)" language for context 100 and is well below the endpoint anchors, so it
  cannot be accused of being set to force a pass.

### 7.2 Verdicts

Let `N2 = N(2)`, `K2_ = K(2)`, `N100 = N(100)`, `K100 = K(100)`.

- **verified** iff **all** of:
  1. `N2 ≥ 0.90` — Newtonian representation present at the short endpoint;
  2. `K100 ≥ 0.90` — Keplerian representation present at the long endpoint;
  3. `N2 − N100 ≥ 0.20` — Newtonian support **falls** materially from block 2
     to block 100;
  4. `K100 − K2_ ≥ 0.20` — Keplerian support **rises** materially from block 2
     to block 100.

  The 0.20 gap is the materiality threshold for the crossover direction; it is
  large enough that both-ends-high noise (e.g. all four values ≈ 0.95) cannot
  satisfy it, directly addressing the sealed rule that "high probe scores at
  both endpoints without a crossover do not verify the claim."

- **refuted** iff the representation that should be present is absent **or**
  the crossover runs the wrong way:
  - `N2 < 0.50` (Newtonian essentially absent where the paper reports 0.999); or
  - `K100 < 0.50` (Keplerian essentially absent where the paper reports 0.998); or
  - `N100 − N2 ≥ 0.20` (Newtonian rises with context — wrong direction); or
  - `K2_ − K100 ≥ 0.20` (Keplerian falls with context — wrong direction).

- **inconclusive** for every other finite outcome, including: representations
  present but the crossover gap below 0.20, borderline quality between 0.50 and
  0.90 with a weak gap, or any missing/failed/unverifiable source run.

### 7.3 Transition-shape assessment (descriptive)

The full `{1,2,5,10,20,50,100}` curves for `N(b)` and `K(b)` are reported
descriptively to characterize the phase transition (Figure 6c). No monotonicity
or specific midpoint location is required for the verdict; the endpoints and
their directional gaps carry the claim.

### 7.4 Secondary held-out report

The `held_out_r2` scheme is the stricter test and is reported alongside. For
each target, its layer is chosen using training-split `r2_last` only and its
held-out score is then read at that fixed layer; no held-out score participates
in layer selection. If the in-sample scheme yields `verified` but the held-out
scheme does not show the crossover direction at the endpoints, the verdict is
recorded as **verified (in-sample) / not-replicated (held-out)** rather than
silently upgraded. The held-out report is secondary and non-verdict-bearing;
the primary claim-comparable scheme remains the in-sample one because that is
what the paper's Figure 6 reports.

## 8. Execution and verification chain

**Verifier boundary.** Final-step probe tables are independently recomputed
from persisted final-step activations, targets, sample/identity mappings, and
estimator settings. Historical probe curves are descriptive producer evidence
protected by manifest hashes; they are not independently replayed unless the
full per-evaluation probe inputs are persisted.

At every execution and verification boundary, the complete run config is
re-authenticated against the sealed config bytes and canonical reconstruction;
caller-supplied dataclass fields are never treated as authority.
`supports_claim_verdict` is descriptive, not an authorization bit: individual
runs cannot issue a claim verdict, and only the authenticated seven-source
aggregate may do so.

1. **Dataset pin.** Generate `data_cv` in an isolated step; record and pin the
   per-file and aggregate manifest hashes.
2. **Preflight.** Single T4 container: CUDA capability, matmul, and a
   forward/backward/optimizer gate for the largest-effective-batch block size
   (block size 1, batch 12800) to catch memory/step-time hazards before any
   evidence generation.
3. **Seven confirmatory runs.** One fresh single-use T4 container per block
   size, serially (no shared-Volume races), each promoting its verified bundle.
4. **Independent source replay.** Each bundle replayed in a separate fresh
   container with training disabled; the verifier recomputes the probe R²
   tables from the persisted activations/evidence and checks every hash.
5. **Crossover evaluation.** The Section 7 rule is evaluated against the seven
   verified final-step summaries by a sealed evaluator that reads only verified
   bundles.
6. **Final replay.** The crossover evaluation is replayed in a fresh
   container, mirroring K2's final-seal pattern.

Every verification is receipt-recorded with artifact SHA-256, container ID,
and pass/fail counts, exactly as with K2.

## 9. Known hazards

- **Batch scaling.** Block sizes 1 and 2 use effective batches 12800 and 6400.
  Preflight must confirm memory and step-time headroom; a block size that
  cannot train at its sealed batch on a T4 is a protocol blocker, not a licence
  to silently change the batch.
- **Stochastic probes.** The released code probes on a `torch.randint` sample
  of training trajectories each eval. The sampling seed/indices must be
  recorded per eval step so the verifier can reproduce the exact activations
  sample; otherwise probe R² is not independently recomputable.
- **Held-out probe split.** The held-out scheme scores probes on held-out
  trajectories, which for chopped block sizes map back to orbital identities.
  The mapping from chopped sequence to orbital identity is part of the sealed
  evidence and must be recorded for verification. It reuses the paper-style
  sequence-row indices on the equal-sized test table and consumes no additional
  global RNG draw.
- **`weights_only` loading.** Orbital-parameter chunks are stored as Python
  source (`.py`) and trajectory chunks as tensors; only tensor payloads are
  loaded with `torch.load(weights_only=True)`, and any metadata requiring a
  wider unpickler must use a narrow, enumerated allowlist, never an open one.
