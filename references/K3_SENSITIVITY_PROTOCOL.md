# K3-S Endpoint Seed-Sensitivity Protocol

**Frozen:** 2026-08-11T14:07:40Z  
**Status at freeze:** no K3-S GPU result existed  
**Parent claim:** K3, formally inconclusive  
**Parent run:** `k3-confirmatory-20260811t105710z-65ed122`  
**Parent config SHA-256:** `387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e`  
**K3-S config:** `configs/k3_seed_sensitivity.json`  
**K3-S config SHA-256:** `94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d`

### Pre-result provenance amendment

Before any K3-S run was launched, the config was amended to seal the parent project
commit, parent project-bundle SHA-256, and complete six-file artifact SHA-256 map
for both parent endpoints. These values are decision-independent historical
identities copied from the already completed parent fresh-verifier receipts.
A parent endpoint is admissible only when its producer and fresh-verifier receipts
agree with those sealed identities and a stable snapshot of the current parent
bundle matches the complete sealed artifact map. Numerical source verification
uses a detached checkout at the sealed parent commit; K3-S sources use the sealed
extension checkout. The two project identities must never be conflated.

## Question

Does the original K3 endpoint result remain non-supportive across independent training seeds under the released, shape-dependent initialization procedure, or was the seed-1 result atypical? Separately, is a fresh seed-1 execution metrically repeatable on the pinned Modal/CUDA stack?

This is a prospective sensitivity extension. It does not replace or retroactively modify the original K3 confirmatory verdict.

## Frozen conditions

- Endpoint block sizes only: `B = {2, 100}`.
- Training seeds: `{1, 2, 3, 4, 5}`.
- The original K3 seed-1 artifacts remain the seed-1 member of the cross-seed aggregate.
- A newly produced seed-1 pair is used only for execution-repeatability diagnostics and cannot replace the original pair.
- Seeds 2–5 use the exact original dataset, model, optimizer, training length, effective-batch formula, probe sample size, paper-style probe, and held-out probe machinery.
- Initialization remains the released shape-dependent same-seed procedure. Common initialization is deliberately not part of K3-S.
- Every producer bundle requires same-container verification, persistence hash comparison, and a fresh independent verifier container.
- Modal is pinned to `1.5.3`, T4, `max_containers=1`, `retries=0`.

## Stage 1: execution-repeatability gate

Run new seed-1 bundles at `B=2` and `B=100`. Compare against the original seed-1 endpoints.

Report:

- byte identity of initial and final checkpoint states (diagnostic only; not required);
- absolute differences in the four primary paper-style family means: Newtonian and Keplerian at both endpoints;
- absolute differences in the two directional gaps:
  - `newtonian_gap = N(B=2) - N(B=100)`;
  - `keplerian_gap = K(B=100) - K(B=2)`;
- held-out score differences without a stability threshold.

The repeatability gate passes only when:

- every primary endpoint family-score absolute difference is at most `0.01`; and
- every primary directional-gap absolute difference is at most `0.02`.

If this gate fails, classify K3-S as `execution_unstable`, stop before seeds 2–5, and diagnose execution determinism. No rerun may be selected as the more favorable seed-1 result.

## Stage 2: cross-seed endpoint sensitivity

If Stage 1 passes, run seeds 2–5 at both endpoints. Construct the five-seed set from the original seed-1 pair plus new seeds 2–5.

For each seed, apply the original K3 paper-style endpoint rule:

- `N(B=2) >= 0.90`;
- `K(B=100) >= 0.90`;
- `N(B=2) - N(B=100) >= 0.20`;
- `K(B=100) - K(B=2) >= 0.20`.

The original `0.50` absence threshold remains a refutation boundary, not an additional support requirement. The aggregate reports individual support/refutation/inconclusive status, the support and refutation counts, and median plus full range for every endpoint score and directional gap.

Because there are only five independent training seeds, K3-S makes no population confidence-interval claim.

Final K3-S classification:

- `consistent_support`: 5/5 seeds satisfy the original support rule;
- `consistent_non_support`: 0/5 seeds satisfy the original support rule;
- `seed_sensitive`: 1–4/5 seeds satisfy the original support rule;
- `execution_unstable`: Stage 1 failed.

## Local diagnostics

These diagnostics use only pre-existing parent K3 endpoint evidence and therefore do not assess training-seed variability.

1. Recompute paper-style and held-out family scores at the single architecture-invariant site `after_ln_f`, then compare with the original per-target maximum across 13 sites.
2. For held-out endpoint family means, perform 5,000 cluster-bootstrap resamples with RNG seed `8497` and orbital identity as the resampling unit.
3. Bootstrap endpoints independently because the sampled identity sets differ: only 89 identities overlap between endpoint evidence sets, and the sampled rows are not equal.
4. Report percentile 95% intervals for endpoint held-out family means and directional gaps.
5. Label all intervals as conditional probe-measurement uncertainty, not training-run uncertainty.

## Controlled common-initialization extension

K3-S does not authorize common-initialization runs. A separate sealed config and paid-compute approval are required. Such an extension is warranted only if the repeatability gate passes and the five-seed result is `seed_sensitive`.

## Compute gate

Measured parent producer times were 384.749 seconds for `B=2` and 1,353.738 seconds for `B=100`. Ten new producers project to 2.415 requested-container hours and approximately USD 2.19 at current standard Modal T4/CPU/memory rates. Conservative producer, verifier, and startup headroom projects approximately 2.9 hours and USD 2.64 metered. The hard timeout envelope for ten producers plus ten verifiers is 6.667 requested-container hours and approximately USD 6.05 before any regional multiplier. Modal's current month billing reports zero billed cost because metered usage has been credit-covered, but remaining credit balance is unavailable.

No paid GPU function may launch until Nastya approves this disclosed scope and ceiling.
