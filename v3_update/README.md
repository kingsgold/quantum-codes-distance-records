# Quantum Codes Distance Records (v3.0.0 Verification Bundle)

**Author:** Zining Li (Independent Researcher)
**License:** MIT (code) / CC-BY-4.0 (data and documentation)
**Release:** `v3.0.0` (upgrade to `v1.0.0` and `v2.0.0`, preserving prior tags and files)

This self-contained package holds the parity-check matrices, logical-operator witnesses, public literature baselines, Python GF(2) verification scripts, destructive negative controls, and CUDA certifier sources for the `v3.0.0` dataset of finite-length quantum stabilizer codes (Track A) and weight-8 cyclic Generalized Bicycle (GB) qLDPC CSS codes (Track B).

## Verified Counts

- **Track A (pure `GF(4)` stabilizer codes, `n <= 256`, `D = 8..12`):** `250` non-dominated codes (`D=8: 42`, `D=9: 61`, `D=10: 67`, `D=11: 47`, `D=12: 33`), comprising `217` records from rounds `1..10` (`164` in `v1.0.0`, `37` added in `v2.0.0`, `16` added in `r10`), `16` from `r11`, and `17` new `r12` records (`5` at `D=11`, `12` at `D=12`). All `250/250` symplectic weight-`D` logical witnesses verify in pure Python. Table closure gains: `538` raised `(n, k)` cells over `codetables.de` plus Girard (arXiv:2611.08744) ABC closure (AB-only from ours), `1,779` over `codetables.de` (full ABC), and `1,681` over `codetables.de` (AB-only).
- **Track B (`w = 8` cyclic GB qLDPC codes):** `34` entries (`32` unique isomorphism classes) and `26` unique dual-certified (or higher: `19` dual, `6` triple, `1` quad) classes across `8` parameter families, led by `[[210,12,20]]` (`kd^2/n = 22.8571`), seven `[[150,10,16]]`, and four `[[182,8,19]]`. All `68/68` X/Z logical witnesses verify in pure Python. A permutation-invariant CSS check-matrix signature proves `18/18` `r12` entries pairwise non-isomorphic. Zero baseline triples dominate any entry at certified `d_lb` across `248` triples (`178` compiled literature codes plus `40` from arXiv:2606.17268 and `30` from arXiv:2609.06572, ignoring check weight).
- **Destructive negative controls (`verify_v3.py`):** `6/6` rejected (bit-flip commutativity break, dropped row rank mismatch, mutated syndrome witness, stabilizer row passed as Track A witness, CSS orthogonality break, and `Hx` row passed as Track B X witness).

## Scope and Disclosures

1. **Optimality remains open:** All distance bounds apply to explicit finite-length codes. Closing the remaining gap to Grassl upper bounds remains open.
2. **CPU vs GPU replay:** `reproduce_all.sh` runs exact GF(2) verification of commutativity/orthogonality, dimensions, ranks, check weights, `250/250` Track A and `68/68` Track B upper-bound witnesses, non-domination, closure counts, non-isomorphism, and `6/6` negative controls on CPU with zero external dependencies. Re-running the exhaustive distance lower-bound searches from scratch requires compiling and executing the CUDA sources in `cuda/` on a CUDA GPU.
3. **Single-engine Track B disclosures (`6`):** Codes `r12_c034` and `r12_c036..r12_c040` (`C_105 [[210,12,20]]`) are included for completeness after passing `cert_gb_rref_indep_gpu_r11.cu` (`d_lb = 20 = d_ub`), and are excluded from the `26` dual-certified classes because independent CRT certification was not executed for them in `r12`.
4. **Excluded preliminary codes (`2`):** `r12_c026` and `r12_c027` (`C_105 [[210,8,>=20]]`, `d_ub = 21`) were probed only to `d_lb = 20` by single-engine RREF and excluded because `[[210,8,20]]` is Pareto-dominated by `[[208,10,20]]`.
5. **Toolchain note:** This package uses the Python 3 standard library only (plus optional NVIDIA `nvcc` for `cuda/*.cu`).

## Cold Replay Command

```sh
env -i PATH="/usr/bin:/bin" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 sh reproduce_all.sh
```

Expected exit code: `0`.

## Contents

- `reproduce_all.sh`: End-to-end CPU cold replay script.
- `verify.py`: Exact GF(2) CSS and binary symplectic stabilizer verifier (`--self-test`).
- `verify_v3.py`: Full verification of `250` Track A codes, `34` Track B entries, witnesses, closures, baselines, isomorphism invariants, and `6` negative controls.
- `track_a/`: `track_a_250_ledger.json` and `codes/*.txt` (`250` parity-check matrices).
- `track_b/`: `track_b_ledger.json` and `codes/*.json` (`34` CSS matrices).
- `baselines/`: `codetables_q4_1_256.json`, `girard_direct.csv`, `girard_raised_entries.csv`, `sota_all178.json`, extracted parameter triples (`arxiv_2606_17268_triples.json`, `arxiv_2609_06572_triples.json`), and `closure_check.py`.
- `cuda/`: CUDA source files (`engine_r12.cu`, `cert_indep_r12.cu`, `cert_gb_crt_gpu_r12.cu`, `cert_gb_rref_indep_gpu_r11.cu`, `cert_css_gpu_r10.cu`, `cert_css_indep_gpu_r10.cu`).
- `LICENSE`, `zenodo_metadata.json`.
