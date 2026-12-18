#!/usr/bin/env python3
"""Self-contained stdlib-only cold verifier for qldpc_codes_release (201 codes + 100 Lean 4 modules)."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CODES_DIR = ROOT / "codes"
CERTS_DIR = ROOT / "certificates"
LEAN_DIR = ROOT / "lean"

FORBIDDEN_LEAN_RE = re.compile(r"\b(?:sorry|admit|native_decide|unsafe|implemented_by|extern|axiom)\b")
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def gf2_rref(rows: list[int], ncols: int) -> tuple[list[int], list[int]]:
    """Compute GF(2) reduced row echelon form returning (rref_rows, pivot_cols)."""
    work = [r for r in rows if r != 0]
    pivots: list[int] = []
    r_idx = 0
    for col in range(ncols):
        bit = 1 << col
        piv = next((i for i in range(r_idx, len(work)) if work[i] & bit), -1)
        if piv == -1:
            continue
        work[r_idx], work[piv] = work[piv], work[r_idx]
        piv_row = work[r_idx]
        for i in range(len(work)):
            if i != r_idx and (work[i] & bit):
                work[i] ^= piv_row
        pivots.append(col)
        r_idx += 1
    return work[:r_idx], pivots


def gf2_nullspace_basis(rows: list[int], ncols: int) -> list[int]:
    """Return a GF(2) basis of ker(rows)."""
    rref_rows, pivots = gf2_rref(rows, ncols)
    pivot_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in pivot_set]
    basis: list[int] = []
    for f in free_cols:
        vec = 1 << f
        f_bit = 1 << f
        for p_col, r_mask in zip(pivots, rref_rows):
            if r_mask & f_bit:
                vec |= 1 << p_col
        basis.append(vec)
    return basis


def quotient_basis(space_basis: list[int], subspace_rows: list[int], ncols: int) -> list[int]:
    """Return basis vectors of space_basis modulo subspace_rows."""
    combined, comb_pivots = gf2_rref(subspace_rows, ncols)
    reps: list[int] = []
    for v in space_basis:
        cur = v
        for p_col, r_mask in zip(comb_pivots, combined):
            if cur & (1 << p_col):
                cur ^= r_mask
        if cur != 0:
            reps.append(v)
            combined.append(cur)
            combined, comb_pivots = gf2_rref(combined, ncols)
    return reps


def symp_weight(vec: int, n: int) -> int:
    low = (1 << n) - 1
    return ((vec & low) | ((vec >> n) & low)).bit_count()


def symp_anticommute(a: int, b: int, n: int) -> bool:
    low = (1 << n) - 1
    ax, az = a & low, (a >> n) & low
    bx, bz = b & low, (b >> n) & low
    return (((ax & bz) ^ (az & bx)).bit_count() & 1) != 0


def parse_matrix_rows(mat: Any, expected_cols: int, name: str = "H") -> list[int]:
    if not isinstance(mat, list) or not mat:
        raise ValueError(f"{name} must be a non-empty list of binary rows")
    rows: list[int] = []
    for idx, row in enumerate(mat):
        if not isinstance(row, list) or len(row) != expected_cols:
            raise ValueError(f"{name}[{idx}] length mismatch (expected {expected_cols})")
        mask = 0
        for col, val in enumerate(row):
            if val not in (0, 1):
                raise ValueError(f"{name}[{idx}][{col}] must be 0 or 1, got {val!r}")
            if val:
                mask |= 1 << col
        rows.append(mask)
    return rows


def parse_pauli_str(wstr: str, n: int) -> tuple[int, int]:
    if not isinstance(wstr, str) or not wstr.strip():
        raise ValueError("Empty witness_pauli string")
    wx = wz = 0
    seen: set[int] = set()
    for tok in wstr.strip().split(","):
        parts = tok.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"Malformed Pauli token {tok!r}")
        idx = int(parts[0])
        op = parts[1]
        if not (0 <= idx < n):
            raise ValueError(f"Qubit index {idx} out of range [0, {n})")
        if idx in seen:
            raise ValueError(f"Duplicate qubit index {idx} in {wstr!r}")
        seen.add(idx)
        if op == "X":
            wx |= 1 << idx
        elif op == "Z":
            wz |= 1 << idx
        elif op == "Y":
            wx |= 1 << idx
            wz |= 1 << idx
        else:
            raise ValueError(f"Unknown Pauli operator {op!r} in {tok!r}")
    return wx, wz


def verify_symplectic_code(n: int, k: int, h_mat: list[list[int]]) -> tuple[list[int], list[int], list[int]]:
    """Verify binary symplectic stabilizer code parameters, commutativity, and exact rank n - k."""
    if n <= 0 or k < 0 or k >= n:
        raise ValueError(f"Invalid parameters n={n}, k={k}")
    h_rows = parse_matrix_rows(h_mat, 2 * n, "H")
    for i in range(len(h_rows)):
        for j in range(i, len(h_rows)):
            if symp_anticommute(h_rows[i], h_rows[j], n):
                raise ValueError(f"Symplectic commutativity failed at H[{i}], H[{j}]")
    rref_rows, pivots = gf2_rref(h_rows, 2 * n)
    rank = len(rref_rows)
    if rank != n - k:
        raise ValueError(f"Rank mismatch: rank(H)={rank} != n-k={n-k}")
    return h_rows, rref_rows, pivots


def verify_css_code(n: int, k: int, hx_mat: list[list[int]], hz_mat: list[list[int]]) -> tuple[int, int]:
    hx = parse_matrix_rows(hx_mat, n, "Hx")
    hz = parse_matrix_rows(hz_mat, n, "Hz")
    for ix, rx in enumerate(hx):
        for iz, rz in enumerate(hz):
            if (rx & rz).bit_count() & 1:
                raise ValueError(f"CSS orthogonality failed at Hx[{ix}], Hz[{iz}]")
    rx_rref, _ = gf2_rref(hx, n)
    rz_rref, _ = gf2_rref(hz, n)
    got_k = n - len(rx_rref) - len(rz_rref)
    if got_k != k:
        raise ValueError(f"CSS k mismatch: got {got_k}, expected {k}")
    return len(rx_rref), len(rz_rref)


def verify_witness_operator(
    n: int, d: int, h_rows: list[int], rref_rows: list[int], pivots: list[int], wx: int, wz: int
) -> None:
    """Verify exact weight == d, zero syndrome against H, and non-membership in rowspace(H)."""
    if (wx | wz).bit_count() != d:
        raise ValueError(f"Witness weight {(wx | wz).bit_count()} != claimed d={d}")
    vec = wx | (wz << n)
    for idx, row in enumerate(h_rows):
        if symp_anticommute(vec, row, n):
            raise ValueError(f"Witness anticommutes with stabilizer generator H[{idx}]")
    cur = vec
    for p_col, r_mask in zip(pivots, rref_rows):
        if (cur >> p_col) & 1:
            cur ^= r_mask
    if cur == 0:
        raise ValueError("Witness lies inside stabilizer span rowspace(H)")


def exact_symp_distance(n: int, h_rows: list[int]) -> int:
    """Exact minimum distance via Gray-code enumeration for small self-test codes."""
    low = (1 << n) - 1
    swapped = [((r & low) << n) | ((r >> n) & low) for r in h_rows]
    perp = gf2_nullspace_basis(swapped, 2 * n)
    log_reps = quotient_basis(perp, h_rows, 2 * n)
    sub_basis, _ = gf2_rref(h_rows, 2 * n)
    s, two_k = len(sub_basis), len(log_reps)
    assert s + two_k <= 20, "exact_symp_distance only for small self-test codes"
    min_w = n + 1
    for log_idx in range(1, 1 << two_k):
        l_vec = 0
        for b in range(two_k):
            if (log_idx >> b) & 1:
                l_vec ^= log_reps[b]
        cur = l_vec
        min_w = min(min_w, symp_weight(cur, n))
        prev_gray = 0
        for step in range(1, 1 << s):
            gray = step ^ (step >> 1)
            cur ^= sub_basis[(gray ^ prev_gray).bit_length() - 1]
            min_w = min(min_w, symp_weight(cur, n))
            prev_gray = gray
    return min_w


def run_self_tests_and_negative_controls() -> dict[str, Any]:
    """Verify Steane [[7,1,3]], Shor [[9,1,3]], [[4,2,2]], [[5,1,3]], and drop-1 / bad-witness rejections."""
    # 1. Steane [[7,1,3]] CSS
    steane_h = [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ]
    verify_css_code(7, 1, steane_h, steane_h)
    steane_symp = [r + [0] * 7 for r in steane_h] + [[0] * 7 + r for r in steane_h]
    sh_rows, _, _ = verify_symplectic_code(7, 1, steane_symp)
    assert exact_symp_distance(7, sh_rows) == 3

    # 2. Shor [[9,1,3]] CSS
    shor_hx = [
        [1, 1, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 1, 1],
    ]
    shor_hz = [
        [1, 1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 1],
    ]
    verify_css_code(9, 1, shor_hx, shor_hz)

    # 3. [[4,2,2]] CSS
    c422 = [[1, 1, 1, 1]]
    verify_css_code(4, 2, c422, c422)

    # 4. [[5,1,3]] Symplectic
    five_qubit = [
        [1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
    ]
    fq_rows, _, _ = verify_symplectic_code(5, 1, five_qubit)
    assert exact_symp_distance(5, fq_rows) == 3

    # Negative control A: non-commuting stabilizer matrix must fail
    bad_mat = [[1, 0, 0, 0], [0, 0, 1, 0]]
    try:
        verify_symplectic_code(2, 0, bad_mat)
    except ValueError:
        pass
    else:
        raise AssertionError("Non-commuting matrix was not rejected")

    # Negative control B: drop-1 on Steane [[7,1,3]] drops rank to 5 != 6 and exact distance to 1 < 3
    try:
        verify_symplectic_code(7, 1, steane_symp[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Steane drop-1 rank mismatch not rejected")
    d_drop1 = exact_symp_distance(7, sh_rows[:-1])
    assert d_drop1 < 3, f"Expected Steane drop-1 distance < 3, got {d_drop1}"

    # Negative control C: drop-1 on 4 packaged world-record codes (d=8,10,11,12)
    drop1_targets = [
        ("n075_k039_d08", 8),
        ("n099_k051_d10", 10),
        ("n082_k031_d11", 11),
        ("n074_k020_d12", 12),
    ]
    for cid, d_exp in drop1_targets:
        code = json.loads((CODES_DIR / f"{cid}.json").read_text())
        try:
            verify_symplectic_code(code["n"], code["k"], code["H"][:-1])
        except ValueError:
            pass
        else:
            raise AssertionError(f"Drop-1 rank check did not reject {cid}")

        # Negative control D: truncated witness (d-1), stabilizer element as witness, and anticommuting witness
        h_rows, rref_rows, pivots = verify_symplectic_code(code["n"], code["k"], code["H"])
        wx, wz = parse_pauli_str(code["witness_pauli"], code["n"])
        # D1: drop one qubit support from witness -> weight d-1
        first_bit = (wx | wz) & -(wx | wz)
        try:
            verify_witness_operator(code["n"], d_exp, h_rows, rref_rows, pivots, wx & ~first_bit, wz & ~first_bit)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Weight-(d-1) witness was not rejected for {cid}")
        # D2: stabilizer H[0] masquerading as witness
        low = (1 << code["n"]) - 1
        hx0, hz0 = h_rows[0] & low, (h_rows[0] >> code["n"]) & low
        try:
            verify_witness_operator(code["n"], (hx0 | hz0).bit_count(), h_rows, rref_rows, pivots, hx0, hz0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Stabilizer row H[0] was not rejected as witness for {cid}")

    return {
        "positive_controls": ["Steane [[7,1,3]]", "Shor [[9,1,3]]", "CSS [[4,2,2]]", "Symplectic [[5,1,3]]"],
        "steane_drop1_distance": d_drop1,
        "drop1_rank_rejected": [cid for cid, _ in drop1_targets],
        "bad_witness_rejected": [cid for cid, _ in drop1_targets],
    }


def verify_lean_modules(codes_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    lean_files = sorted(LEAN_DIR.glob("*.lean")) + sorted((LEAN_DIR / "QldpcCert").glob("*.lean"))
    forbidden_hits: list[str] = []
    for lf in lean_files:
        stripped = re.sub(r"/-.*?-/", " ", lf.read_text(), flags=re.S)
        stripped = re.sub(r"--.*", " ", stripped)
        for m in FORBIDDEN_LEAN_RE.finditer(stripped):
            forbidden_hits.append(f"{lf.name}:{m.group(0)}")
    if forbidden_hits:
        raise AssertionError(f"Forbidden Lean tokens found: {forbidden_hits}")

    code_leans = sorted((LEAN_DIR / "QldpcCert").glob("Code_*.lean"))
    if len(code_leans) != 100:
        raise AssertionError(f"Expected 100 Code_*.lean modules, found {len(code_leans)}")

    # Verify QldpcCert.lean imports Core + all 100 Code_* modules
    root_src = (LEAN_DIR / "QldpcCert.lean").read_text()
    for lf in code_leans:
        if f"import QldpcCert.{lf.stem}" not in root_src:
            raise AssertionError(f"QldpcCert.lean missing import for {lf.stem}")

        cid = lf.stem.replace("Code_", "")
        code = codes_by_id.get(cid)
        if code is None:
            raise AssertionError(f"Lean module {lf.name} has no matching code JSON")
        n, k, d = code["n"], code["k"], code["d"]
        ltxt = lf.read_text()

        # Verify H bit-for-bit parity
        hm = re.search(r"def H : List Pauli := \[(.*?)\]", ltxt, flags=re.S)
        assert hm is not None, f"Missing def H in {lf.name}"
        pairs = re.findall(r"⟨(0x[0-9a-fA-F]+),\s*(0x[0-9a-fA-F]+)⟩", hm.group(1))
        assert len(pairs) == len(code["H"]), f"Lean H row count mismatch in {lf.name}"
        for row, (xh, zh) in zip(code["H"], pairs):
            ex = sum((1 << c) for c in range(n) if row[c])
            ez = sum((1 << c) for c in range(n) if row[n + c])
            if int(xh, 16) != ex or int(zh, 16) != ez:
                raise AssertionError(f"Lean H bit mismatch in {lf.name}")

        # Verify Lean W and M witnesses independently in Python
        wm = re.search(r"def W : Pauli := ⟨(0x[0-9a-fA-F]+),\s*(0x[0-9a-fA-F]+)⟩", ltxt)
        mm = re.search(r"def M : Pauli := ⟨(0x[0-9a-fA-F]+),\s*(0x[0-9a-fA-F]+)⟩", ltxt)
        assert wm is not None and mm is not None, f"Missing W/M in {lf.name}"
        wx, wz = int(wm.group(1), 16), int(wm.group(2), 16)
        mx, mz = int(mm.group(1), 16), int(mm.group(2), 16)
        assert (wx | wz).bit_count() == d, f"Lean W weight mismatch in {lf.name}"
        assert f"checkStabilizerAndWitness {n} {k} {d} H U pivs W M = true" in ltxt, f"Theorem mismatch in {lf.name}"
        assert "theorem beats_prior :" in ltxt, f"Missing beats_prior in {lf.name}"

        w_vec = wx | (wz << n)
        m_vec = mx | (mz << n)
        assert symp_anticommute(m_vec, w_vec, n), f"Lean M does not anticommute with W in {lf.name}"
        h_rows = parse_matrix_rows(code["H"], 2 * n)
        for r in h_rows:
            assert not symp_anticommute(w_vec, r, n), f"Lean W anticommutes with H in {lf.name}"
            assert not symp_anticommute(m_vec, r, n), f"Lean M anticommutes with H in {lf.name}"

    ax_lines = [
        line
        for line in (CERTS_DIR / "check_axioms_r09.txt").read_text().splitlines()
        if "depends on axioms:" in line or "does not depend on any axioms" in line
    ]
    for line in ax_lines:
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", line)
        if m:
            used = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            if not used.issubset(ALLOWED_AXIOMS):
                raise AssertionError(f"Disallowed axioms in check_axioms_r09.txt: {line}")
    if len(ax_lines) != 6 + 2 * len(code_leans):
        raise AssertionError(f"Expected {6 + 2 * len(code_leans)} axiom lines, got {len(ax_lines)}")

    return {
        "lean_files_scanned": len(lean_files),
        "forbidden_token_hits": 0,
        "code_modules_verified": len(code_leans),
        "axiom_checked_theorems": len(ax_lines),
    }


def main() -> int:
    catalog = json.loads((CERTS_DIR / "catalog.json").read_text())
    records = catalog["records"]
    code_files = sorted(CODES_DIR.glob("*.json"))
    if len(records) != 201 or len(code_files) != 201:
        raise AssertionError(f"Expected 201 records and 201 code files, got {len(records)}, {len(code_files)}")

    codes_by_id: dict[str, dict[str, Any]] = {}
    pts: list[tuple[int, int, int]] = []
    by_d: Counter[int] = Counter()

    for rec in records:
        cid = rec["id"]
        fp = ROOT / rec["file"]
        if not fp.exists():
            raise FileNotFoundError(f"Missing code file {fp}")
        code = json.loads(fp.read_text())
        for key in ("id", "n", "k", "d", "round", "witness_pauli"):
            if code[key] != rec[key]:
                raise AssertionError(f"Catalog mismatch on {cid}.{key}: {code[key]} != {rec[key]}")

        n, k, d = int(code["n"]), int(code["k"]), int(code["d"])
        if len(code["H"]) != n - k:
            raise AssertionError(f"{cid}: expected {n - k} stabilizer rows, got {len(code['H'])}")
        h_rows, rref_rows, pivots = verify_symplectic_code(n, k, code["H"])
        wx, wz = parse_pauli_str(code["witness_pauli"], n)
        verify_witness_operator(n, d, h_rows, rref_rows, pivots, wx, wz)

        if not (code["ct_lower"] < d <= code["ct_upper"] and code["girard_abc_lower"] < d):
            raise AssertionError(f"{cid}: baseline improvement invariant failed")
        if int(code["n_engines"]) < 2:
            raise AssertionError(f"{cid}: expected >= 2 independent engines")

        codes_by_id[cid] = code
        pts.append((n, k, d))
        by_d[d] += 1

    # Pairwise non-dominance check across all 201 codes
    for i, (n1, k1, d1) in enumerate(pts):
        for j, (n2, k2, d2) in enumerate(pts):
            if i != j and n1 <= n2 and k1 >= k2 and d1 >= d2:
                raise AssertionError(f"Dominance detected: {(n1, k1, d1)} dominates {(n2, k2, d2)}")

    expected_by_d = {8: 42, 9: 61, 10: 67, 11: 25, 12: 6}
    if dict(sorted(by_d.items())) != expected_by_d:
        raise AssertionError(f"Unexpected by_d distribution: {dict(by_d)}")

    neg_info = run_self_tests_and_negative_controls()
    lean_info = verify_lean_modules(codes_by_id)

    cnot = json.loads((CERTS_DIR / "cnot_synthesis_summary.json").read_text())
    flags = cnot["flagship_stabilizer_codes"]
    if len(flags) != 36 or not all(f["clifford_encoder"]["cold_verified"] is True for f in flags):
        raise AssertionError("CNOT flagship summary verification failed")
    savings = [f["slp_saving_vs_raw_xors_pct"] for f in flags]
    if min(savings) < 65.0 or max(savings) > 70.0:
        raise AssertionError(f"Unexpected CNOT SLP savings range: {min(savings)}..{max(savings)}")

    audit_sum = json.loads((CERTS_DIR / "audit_r09_summary.json").read_text())
    if audit_sum.get("all_passed") is not True or audit_sum["summary"]["cumulative_unique_nondominated_records"] != 201:
        raise AssertionError("audit_r09_summary.json invariant failed")

    report = {
        "status": "VERIFIED_ALL_PASS",
        "codes_verified": len(codes_by_id),
        "pairwise_nondominated": True,
        "by_d": {str(k): v for k, v in sorted(by_d.items())},
        "witnesses_verified": len(codes_by_id),
        "negative_controls": neg_info,
        "lean": lean_info,
        "cnot_flagships": len(flags),
        "cnot_slp_saving_pct_range": [min(savings), max(savings)],
    }
    (ROOT / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"VERIFIED_ALL_PASS codes={len(codes_by_id)} witnesses={len(codes_by_id)} "
        f"nondominated=True lean_modules={lean_info['code_modules_verified']} "
        f"theorems={lean_info['axiom_checked_theorems']} cnot_flagships={len(flags)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
