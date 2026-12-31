# Quantum Codes Distance Records (v3.0.0)

**Author:** Zining Li (Independent Researcher)
**License:** MIT (code) / CC-BY-4.0 (data & documentation)
**Release:** `v3.0.0` (upgrade to `v2.0.0`, preserving prior files and tags)

This release packages the consolidated, cold-audited dataset of finite-length quantum stabilizer code lower-bound records (**Track A**) and low-weight (`w = 8`) cyclic Generalized Bicycle (GB) qLDPC CSS codes (**Track B**), along with exact pure-Python verification scripts, logical-operator witnesses, sanitized public baselines, and CUDA exact-distance certifier sources.

---

## Verified Headline Results

### Track A — Pure Quantum Stabilizer Codes over `F_4` (`n <= 256`, `D = 8..12`)

- **Consolidated non-dominated records:** **`250`** (`217` from `v2.0.0`/prior rounds + `16` from `r11` + **`17` new `r12` records**: `5` at `D = 11`, `12` at `D = 12`).
- **Breakdown by distance `D`:** `D=8: 42`, `D=9: 61`, `D=10: 67`, `D=11: 47`, `D=12: 33`.
- **Table closure gains (all `n <= 256`):**
  - Raised `(n, k)` cells vs `codetables.de` + Girard (arXiv:2611.08744) ABC closure: **`538`** (AB-only closure from ours)
  - Raised `(n, k)` cells vs `codetables.de` (full ABC closure): **`1,779`**
  - Raised `(n, k)` cells vs `codetables.de` (AB-only closure): **`1,681`**
- **New `r12` records (`17`):**
  - `D = 11` (`5`): `[[202,140,11]]`, `[[210,147,11]]`, `[[214,151,11]]`, `[[222,158,11]]`, `[[226,162,11]]`.
  - `D = 12` (`12`): `[[140,77,12]]`..`[[143,80,12]]` (`r=63`), `[[147,83,12]]`..`[[154,90,12]]` (`r=64`, split-certified `h0+h1` with exact `S_5`/`S_6` enumeration conservation).
- **Witnesses & controls:** `250/250` pure-Python symplectic weight-`D` logical witnesses verified (`syn_zero`, not in stabilizer); `3/3` drop-1 negative controls (`NEG_r12_d11_drop1`, `NEG_r12_d12_r63_drop1`, `NEG_r12_d12_r64_drop1`) detected as `FAIL` (`hits = 14, 4, 1`).

### Track B — `w = 8` Cyclic Generalized Bicycle qLDPC Codes

- **Consolidated entries:** **`34`** (`32` unique isomorphism classes), **`0`** dominators strictly at certified `d_lb` against **`248`** baseline triples (`178` from `sota_all178.json` + `40` from arXiv:2606.17268 + `30` from arXiv:2609.06572, ignoring check weight `w`).
- **Dual-certified unique isomorphism classes:** **`26`** (verified by two algorithmically independent GPU certifiers: `cert_gb_crt_gpu_r12.cu` / `r11` or `cert_css_gpu_r10.cu` vs `cert_gb_rref_indep_gpu_r11.cu`):

| Parameters `[[n, k, d]]` | `kd^2/n` | Unique Dual-Certified Classes |
| --- | ---: | ---: |
| `[[210, 12, 20]]` | `22.8571` | `1` (`r12_c033`, `C_105 GB(4,4)`) |
| `[[150, 10, 16]]` | `17.0667` | `7` (`r12_c001, c002, c004..c008`) |
| `[[182, 8, 19]]` | `15.8681` | `4` (`r12_c017..c020`) |
| `[[98, 8, 13]]` | `13.7959` | `1` |
| `[[154, 8, 16]]` | `13.2987` | `4` |
| `[[156, 8, 16]]` | `13.1282` | `1` |
| `[[186, 6, 20]]` | `12.9032` | `4` |
| `[[114, 6, 14]]` | `10.3158` | `4` |

- **Witnesses & isomorphism:** `68/68` pure-Python X/Z logical witnesses verified (`wt == d_ub`, orthogonal, non-stabilizer); `18/18` `r12` entries pairwise non-isomorphic via exact circulant `(2-row overlap+cross-check, 3-row triangle)` CSS invariant; `9` drop-1 negative controls confirmed `FAIL`.

---

## Honest Scope, Non-Dual Disclosures & Limitations

1. **Finite-length scope:** All Track A distance bounds apply to specific explicit codes for `n <= 256` and `D in {8, 9, 10, 11, 12}` over `F_4`; closing the remaining gap to Grassl upper bounds (global optimality) remains open.
2. **CPU vs GPU replay boundary:** Running `verify_v3.py` on CPU performs exact GF(2) verification of commutativity/orthogonality, code ranks/dimensions, check weights, `250/250` Track A and `68/68` Track B upper-bound logical witnesses, non-domination against all bundled baselines, exact table closures (`538 / 1,779 / 1,681`), and `18/18` Track B non-isomorphism. Re-executing the exhaustive **distance lower-bound** proofs from scratch requires compiling and running the CUDA sources under `cuda/` on a CUDA-capable GPU.
3. **Disclosed single-engine RREF-only Track B codes (`6`):** `r12_c034, r12_c036..r12_c040` (`C_105 [[210,12,20]]`) are included in `track_b/` for completeness and verified by `cert_gb_rref_indep_gpu_r11.cu` (`d_lb = 20 == d_ub = 20`), but are **explicitly NOT counted** in the `26` dual-certified classes because independent CRT certification was not run in `r12`.
4. **Excluded preliminary Track B codes (`2`):** `r12_c026` and `r12_c027` (`C_105 [[210,8,>=20]]`, `d_ub=21`) were probed only to `d_lb = 20` by single-engine RREF and excluded because `[[210,8,20]]` is Pareto-dominated by `[[208,10,20]]` (`sota_52`).
5. **Minor identifier sanitization in `cuda/`:** A few internal variable/comment tokens matching an internal prefix filter were alpha-renamed strictly without altering algorithm logic (`w_{F_4}`, `WEIGHT_BUG`, `need_wP`, `w_sec`, `max_w_sec`, `w_B`, `base_w_no_BR`).

---

## Package Layout

- `verify.py` — Standalone exact GF(2) CSS and binary symplectic stabilizer verifier (`--self-test`).
- `verify_v3.py` — Full cold-replay verifier for all `250` Track A codes, `34` Track B matrices, witnesses, closures, isomorphism invariants, and baselines.
- `track_a/` — `track_a_250_ledger.json` + `codes/*.txt` (`250` stabilizer parity-check matrices).
- `track_b/` — `track_b_ledger.json` + `codes/*.json` (`34` CSS `(Hx, Hz)` matrices).
- `baselines/` — `codetables_q4_1_256.json`, `girard_direct.csv`, `girard_raised_entries.csv`, `sota_all178.json`, email-free extracted `(n, k, d)` triples (`arxiv_2606_17268_triples.json`, `arxiv_2609_06572_triples.json`), and `closure_check.py`.
- `cuda/` — `engine_r12.cu`, `cert_indep_r12.cu`, `cert_gb_crt_gpu_r12.cu`, `cert_gb_rref_indep_gpu_r11.cu`, `cert_css_gpu_r10.cu`, `cert_css_indep_gpu_r10.cu`.
- `zenodo_metadata.json` — Zenodo release metadata (`Li, Zining`).
- `ZERO_HALLUCINATION_AUDIT.json` — Automated hygiene, privacy, binary, and cold-replay audit receipt.

---

## Quick Cold Replay (CPU, Zero External Dependencies)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B verify.py --self-test
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B verify_v3.py
```

Expected exit code: `0`, outputting `track_a_codes_verified: 250`, `track_a_witnesses_verified: "250/250"`, `track_a_raised_ct_plus_girard_ab: 538`, `track_a_raised_ct_abc: 1779`, `track_a_raised_ct_ab_only: 1681`, `track_b_entries_verified: 34`, `track_b_witnesses_verified: "68/68"`, `track_b_dual_certified_unique_classes: 26`, `track_b_rref_only_disclosed: 6`, `track_b_r12_non_isomorphic: "18/18"`, and `track_b_dominators_vs_248_baselines: 0`.
