# Pure Binary Quantum Stabilizer Code Distance Records ($d = 8\dots 12$)

**Author:** Zining Li (`kingsgold`, Independent Researcher)  
**Repository:** <https://github.com/kingsgold/quantum-codes-distance-records>  
**Release:** `v2.0.0` (superseding `v1.0.0`, DOI [`10.5281/zenodo.25365225`](https://doi.org/10.5281/zenodo.25365225))

**201 unique, nondominated pure binary quantum stabilizer codes** $[[n, k, d]]_2$ ($n \in [74, 254]$, $d \in \{8, 9, 10, 11, 12\}$) discovered via Hybrid Affine Subset-Exact $\mathbb{F}_2$ Expurgation, accompanied by explicit weight-$d$ logical witnesses, **100 Lean `v4.36.0` certificate modules** (`206` axiom-checked theorems, `0 sorry`, `0 native_decide`, standard axioms only), and **36 $\mathbb{F}_2$-SLP / Clifford encoder syntheses** (`65.18%–69.22%` XOR reduction).

## Summary of Records

| Distance $d$ | Records | Length Range $n$ | Max $+k$ vs Girard ABC | Max $+k$ vs `codetables.de` | Open $n \le 255$ Girard Gaps |
| :---: | ---: | :---: | ---: | ---: | ---: |
| `8` | **42** | `75..253` | `+3` (`[[253,207,8]]`) | `+5` (`[[216,171,8]]`, `[[245,199,8]]`, `[[253,207,8]]`) | **0** (100% exhausted) |
| `9` | **61** | `89..254` | `+2` (`[[99,56,9]]`, `[[110,66,9]]`, `[[121,76,9]]`, ...) | `+9` (`[[184,135,9]]`, `[[195,145,9]]`, ...) | **0** (100% exhausted) |
| `10` | **67** | `99..253` | `+4` (`[[183,128,10]]`, ..., `[[236,178,10]]`) | `+9` (`[[200,144,10]]`, `[[216,159,10]]`, `[[240,182,10]]`, `[[251,192,10]]`, ...) | **0** (100% exhausted; `57/57` closed) |
| `11` | **25** | `82..147` | `+4` (`[[117,62,11]]`) | `+4` (`[[99,46,11]]`, `[[117,62,11]]`) | **61** (`14/75` closed; $n \le 172$ exhausted) |
| `12` | **6** | `74..109` | `+2` (`[[82,27,12]]`) | `+5` (`[[109,50,12]]`) | **117** (`5/122` closed; $n \le 118$ exhausted) |
| **Total** | **201** | `74..254` | **+312** raised cells vs `codetables.de` + Girard ABC | **+1,257** raised cells vs `codetables.de` alone | **178** |

### All 6 Distance-12 Records
- `[[74, 20, 12]]` (vs `codetables.de` `11–19`, Girard ABC `11`) — Lean module `QldpcCert.Code_n074_k020_d12`
- `[[81, 26, 12]]` (vs `codetables.de` `11–19`, Girard ABC `11`) — Lean module `QldpcCert.Code_n081_k026_d12`
- `[[82, 27, 12]]` (vs `codetables.de` `11–19`, Girard ABC `11`, `+2k`) — Lean module `QldpcCert.Code_n082_k027_d12`
- `[[95, 38, 12]]` (vs `codetables.de` `11–20`, Girard ABC `11`) — Lean module `QldpcCert.Code_n095_k038_d12`
- `[[107, 48, 12]]` (vs `codetables.de` `11–20`, Girard ABC `11`) — Lean module `QldpcCert.Code_n107_k048_d12`
- `[[109, 50, 12]]` (vs `codetables.de` `11–20`, Girard ABC `11`, `+5k` vs `codetables.de`) — Lean module `QldpcCert.Code_n109_k050_d12`

## Repository Layout

- `codes/` — `201` normalized pure binary symplectic stabilizer code JSONs (`<id>.json`), each containing the binary stabilizer check matrix `H` ($r \times 2n$), explicit weight-$d$ logical witness `witness_pauli`, baseline comparisons, and solver provenance.
- `certificates/` — `catalog.json` (`201` records), `audit_r09_summary.json`, `cnot_synthesis_summary.json` (`36` flagship codes, `65.18%–69.22%` XOR saving), and `check_axioms_r09.txt` (`206` theorems).
- `lean/` — Standalone Lean `v4.36.0` project (`QldpcCert.Core` + `100` `Code_*` modules, `0` Mathlib dependencies, `0 sorry`, `0 native_decide`). Kernel-checks stabilizer commutativity, full rank $r = n - k$, explicit weight-$d$ logical witness + anticommuting dual, and `beats_prior`. (The exhaustive pure-distance lower bound $d \ge D$ is certified by dual zero-shared-code MITM engines.)
- `verify_all.py` — Zero-dependency stdlib-only cold verifier for all `201/201` codes, witnesses, pairwise non-dominance, negative controls, Lean bit-parity, and forbidden-token scans.
- `paper.tex` — Preprint summarizing the construction, distance records, formal Lean 4 certification, CNOT/SLP synthesis, and remaining $n \le 255$ gaps.

## Cold Verification

```bash
python3 -B verify_all.py
bash lean/verify_lean.sh --sample   # Fast single-core sample check (requires Lean v4.36.0)
bash lean/verify_lean.sh            # Full 100-module check (requires Lean v4.36.0)
```

## Release v3.0.0

Upgraded to `v3.0.0` (250 consolidated non-dominated pure F_4 stabilizer codes and 26 unique dual-certified w=8 cyclic GB qLDPC classes; see [`v3_update/README.md`](v3_update/README.md) for exact metrics and honest disclosures). All v2.0.0 files are preserved unchanged.
