# Publication snapshot boundary

This public repository is a privacy-preserving snapshot of the completed independent reproduction campaign.

## Source identity

- Private source commit: `2c76552e636cb25d467e14a873c3522678eb5351`
- Private source Git tree: `c4d0d490c39330d3d29db63d7f84b078a8cdeff8`
- Public snapshot repository: `nastyasilavetra-dot/kepler-newton-8497-reproduction`
- Snapshot license holder: Anastasia Mikhaylova

The private source repository and its full development history remain preserved locally. They are not published because historical commit metadata contains a personal email address. Rewriting that history would change commit identities already cited by scientific receipts and provenance records.

## Intentional differences from the source tree

The snapshot was exported from the exact source commit above, then changed only as follows:

1. `HANDOFF.md` was omitted because it was a private, obsolete operational handoff rather than part of the finished research artifact.
2. Machine-specific home-directory paths in generated Trackio metadata and one captured K3 report were replaced with portable relative paths.
3. `LICENSE`, `THIRD_PARTY_NOTICES.md`, this manifest, and public-snapshot explanations in `README.md` were added.
4. `.gitignore` was adjusted to include the five deliberately published K3 V3 artifacts while continuing to ignore generated experiment outputs.
5. `tests/test_build_k3_public_evidence.py` was redirected from private campaign-cache paths to authenticated fixtures under `tests/fixtures/k3_public_evidence/`. Five fixture records are exact bytes from the public V3 evidence bundle; the other twenty are the hash-pinned per-point producer/verifier receipts required by the packager. The success test additionally requires exact V3 output hashes.

No independent harness code, frozen experiment config, protocol, receipt, or scientific artifact byte was changed during snapshot preparation. The only test-code change is the public-fixture path adaptation and stronger published-output assertion described above.

## Evidence authority

The public snapshot commit is a distribution identity, not a replacement for the campaign's evidence identities. Scientific authority remains with:

- the frozen configs and protocols;
- hash-pinned source and verification receipts;
- the canonical public Trackio logbook;
- the public artifact bucket;
- the downloaded-back, byte-verified evidence artifacts.

Historical source commit IDs appearing in those records intentionally refer to the preserved private campaign history and may not resolve in this one-commit public repository.