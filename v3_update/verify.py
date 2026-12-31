#!/usr/bin/env python3
"""Exact GF(2) CSS and binary symplectic stabilizer code verifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _validate_binary_matrix(mat: Any, name: str, expected_cols: int | None = None) -> list[int]:
    if not isinstance(mat, list):
        raise ValueError(f"{name} must be a list of binary rows")
    rows: list[int] = []
    width = expected_cols
    for idx, row in enumerate(mat):
        if not isinstance(row, list):
            raise ValueError(f"{name}[{idx}] must be a list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{name}[{idx}] has length {len(row)}, expected {width}")
        mask = 0
        for bit_idx, val in enumerate(row):
            if val not in (0, 1):
                raise ValueError(f"{name}[{idx}][{bit_idx}] must be 0 or 1, got {val!r}")
            if val:
                mask |= 1 << bit_idx
        rows.append(mask)
    return rows


def gf2_rref(rows: list[int], ncols: int) -> tuple[list[int], list[int]]:
    """Compute GF(2) reduced row echelon form returning (rref_rows, pivot_cols)."""
    work = [r for r in rows if r != 0]
    pivots: list[int] = []
    r_idx = 0
    for col in range(ncols):
        bit = 1 << col
        piv = -1
        for i in range(r_idx, len(work)):
            if work[i] & bit:
                piv = i
                break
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
    """Return a GF(2) basis of {v in F_2^ncols : rows * v^T = 0}."""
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


def _quotient_basis(space_basis: list[int], subspace_rows: list[int], ncols: int) -> list[int]:
    """Return basis vectors of space_basis modulo subspace_rows."""
    rref_sub, sub_pivots = gf2_rref(subspace_rows, ncols)
    combined = list(rref_sub)
    comb_pivots = list(sub_pivots)
    reps: list[int] = []
    for v in space_basis:
        cur = v
        for p_col, r_mask in zip(comb_pivots, combined):
            if cur & (1 << p_col):
                cur ^= r_mask
        if cur != 0:
            reps.append(v)
            # Insert reduced vector into combined echelon basis
            lsb = (cur & -cur).bit_length() - 1
            combined.append(cur)
            comb_pivots.append(lsb)
            combined, comb_pivots = gf2_rref(combined, ncols)
    return reps


def _min_coset_weight_gray(sub_rows: list[int], log_reps: list[int], ncols: int, max_total_dim: int = 20) -> int | None:
    """Exact minimum Hamming weight over non-trivial cosets (L \\ S) when dim(sub)+dim(log) <= max_total_dim."""
    sub_basis, _ = gf2_rref(sub_rows, ncols)
    k = len(log_reps)
    s = len(sub_basis)
    if k == 0:
        return None
    if k + s > max_total_dim:
        raise ValueError(
            f"Exact enumeration skipped: dim(S)+dim(L)={s}+{k}={s+k} exceeds max_total_dim={max_total_dim}; "
            "provide certified dual-solver distance or increase --max-enum-dim"
        )
    min_w = ncols + 1
    # Gray-code iteration over all 2^s stabilizer elements and (2^k - 1) non-trivial logical cosets
    total_log = 1 << k
    total_sub = 1 << s
    for log_idx in range(1, total_log):
        l_vec = 0
        for b in range(k):
            if (log_idx >> b) & 1:
                l_vec ^= log_reps[b]
        cur = l_vec
        w = cur.bit_count()
        if w < min_w:
            min_w = w
        prev_gray = 0
        for step in range(1, total_sub):
            gray = step ^ (step >> 1)
            diff_bit = (gray ^ prev_gray).bit_length() - 1
            cur ^= sub_basis[diff_bit]
            w = cur.bit_count()
            if w < min_w:
                min_w = w
            prev_gray = gray
    return min_w


def _check_css(data: dict[str, Any], exact_dist: bool, max_enum_dim: int) -> dict[str, Any]:
    n = int(data["n"])
    if n <= 0:
        raise ValueError("n must be positive")
    hx_rows = _validate_binary_matrix(data["Hx"], "Hx", expected_cols=n)
    hz_rows = _validate_binary_matrix(data["Hz"], "Hz", expected_cols=n)
    for ix, rx in enumerate(hx_rows):
        for iz, rz in enumerate(hz_rows):
            if (rx & rz).bit_count() & 1:
                raise ValueError(f"CSS orthogonality failed at Hx[{ix}] . Hz[{iz}] = 1 mod 2")
    hx_rref, _ = gf2_rref(hx_rows, n)
    hz_rref, _ = gf2_rref(hz_rows, n)
    rank_x = len(hx_rref)
    rank_z = len(hz_rref)
    k = n - rank_x - rank_z
    if k < 0:
        raise ValueError(f"Invalid ranks: rank_x={rank_x} + rank_z={rank_z} > n={n}")

    wx_rows = [r.bit_count() for r in hx_rows]
    wz_rows = [r.bit_count() for r in hz_rows]
    col_deg = [0] * n
    for r in hx_rows + hz_rows:
        tmp = r
        while tmp:
            lsb = tmp & -tmp
            col_deg[lsb.bit_length() - 1] += 1
            tmp ^= lsb

    res: dict[str, Any] = {
        "status": "EXACT_QEC_PASS",
        "type": "css",
        "n": n,
        "k": k,
        "rank_x": rank_x,
        "rank_z": rank_z,
        "max_check_weight_x": max(wx_rows, default=0),
        "max_check_weight_z": max(wz_rows, default=0),
        "max_qubit_degree": max(col_deg, default=0),
    }

    if exact_dist and k > 0:
        ker_hz = gf2_nullspace_basis(hz_rows, n)
        log_x_reps = _quotient_basis(ker_hz, hx_rows, n)
        ker_hx = gf2_nullspace_basis(hx_rows, n)
        log_z_reps = _quotient_basis(ker_hx, hz_rows, n)
        if len(log_x_reps) != k or len(log_z_reps) != k:
            raise ValueError(f"Logical dimension mismatch: got {len(log_x_reps)}, {len(log_z_reps)} vs k={k}")
        dx = _min_coset_weight_gray(hx_rows, log_x_reps, n, max_total_dim=max_enum_dim)
        dz = _min_coset_weight_gray(hz_rows, log_z_reps, n, max_total_dim=max_enum_dim)
        d = min(dx, dz)  # type: ignore[arg-type]
        res.update({"dx": dx, "dz": dz, "d": d, "kd2_over_n": round(k * d * d / n, 6)})
    return res


def _symplectic_weight(vec: int, n: int) -> int:
    low_mask = (1 << n) - 1
    x_part = vec & low_mask
    z_part = (vec >> n) & low_mask
    return (x_part | z_part).bit_count()


def _check_symplectic(data: dict[str, Any], exact_dist: bool, max_enum_dim: int) -> dict[str, Any]:
    n = int(data["n"])
    if n <= 0:
        raise ValueError("n must be positive")
    h_rows = _validate_binary_matrix(data["H"], "H", expected_cols=2 * n)
    low_mask = (1 << n) - 1
    for i in range(len(h_rows)):
        xi = h_rows[i] & low_mask
        zi = (h_rows[i] >> n) & low_mask
        for j in range(i, len(h_rows)):
            xj = h_rows[j] & low_mask
            zj = (h_rows[j] >> n) & low_mask
            if (((xi & zj) ^ (zi & xj)).bit_count() & 1) != 0:
                raise ValueError(f"Symplectic commutativity failed at H[{i}], H[{j}]")
    h_rref, _ = gf2_rref(h_rows, 2 * n)
    rank_h = len(h_rref)
    k = n - rank_h
    if k < 0:
        raise ValueError(f"Invalid rank: rank_h={rank_h} > n={n}")

    weights = [_symplectic_weight(r, n) for r in h_rows]
    res: dict[str, Any] = {
        "status": "EXACT_QEC_PASS",
        "type": "symplectic",
        "n": n,
        "k": k,
        "rank": rank_h,
        "max_check_weight": max(weights, default=0),
    }

    if exact_dist and k > 0:
        # Symplectic orthogonal complement: swap X and Z halves in rows to use standard dot product
        swapped = [((r & low_mask) << n) | ((r >> n) & low_mask) for r in h_rows]
        perp_basis = gf2_nullspace_basis(swapped, 2 * n)
        log_reps = _quotient_basis(perp_basis, h_rows, 2 * n)
        if len(log_reps) != 2 * k:
            raise ValueError(f"Symplectic quotient dim mismatch: {len(log_reps)} vs 2*k={2*k}")
        sub_basis, _ = gf2_rref(h_rows, 2 * n)
        s = len(sub_basis)
        if s + 2 * k > max_enum_dim:
            raise ValueError(
                f"Symplectic exact enumeration skipped: dim(S)+2k={s}+{2*k}={s+2*k} > {max_enum_dim}"
            )
        min_w = n + 1
        for log_idx in range(1, 1 << (2 * k)):
            l_vec = 0
            for b in range(2 * k):
                if (log_idx >> b) & 1:
                    l_vec ^= log_reps[b]
            cur = l_vec
            w = _symplectic_weight(cur, n)
            if w < min_w:
                min_w = w
            prev_gray = 0
            for step in range(1, 1 << s):
                gray = step ^ (step >> 1)
                diff_bit = (gray ^ prev_gray).bit_length() - 1
                cur ^= sub_basis[diff_bit]
                w = _symplectic_weight(cur, n)
                if w < min_w:
                    min_w = w
                prev_gray = gray
        res.update({"d": min_w, "kd2_over_n": round(k * min_w * min_w / n, 6)})
    return res


def verify_code(data: dict[str, Any], exact_dist: bool = False, max_enum_dim: int = 20) -> dict[str, Any]:
    ctype = data.get("type", "css")
    if ctype == "css":
        return _check_css(data, exact_dist=exact_dist, max_enum_dim=max_enum_dim)
    if ctype == "symplectic":
        return _check_symplectic(data, exact_dist=exact_dist, max_enum_dim=max_enum_dim)
    raise ValueError(f"Unsupported code type: {ctype!r}")


def run_self_test() -> None:
    steane_h = [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ]
    r1 = verify_code({"type": "css", "n": 7, "Hx": steane_h, "Hz": steane_h}, exact_dist=True)
    assert r1["k"] == 1 and r1["dx"] == 3 and r1["dz"] == 3 and r1["d"] == 3, r1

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
    r2 = verify_code({"type": "css", "n": 9, "Hx": shor_hx, "Hz": shor_hz}, exact_dist=True)
    assert r2["k"] == 1 and r2["dx"] == 3 and r2["dz"] == 3 and r2["d"] == 3, r2

    c422_h = [[1, 1, 1, 1]]
    r3 = verify_code({"type": "css", "n": 4, "Hx": c422_h, "Hz": c422_h}, exact_dist=True)
    assert r3["k"] == 2 and r3["d"] == 2, r3

    # Symplectic [[5,1,3]] perfect code
    c513 = {
        "type": "symplectic",
        "n": 5,
        "H": [
            [1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
            [0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
            [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
        ],
    }
    r4 = verify_code(c513, exact_dist=True)
    assert r4["k"] == 1 and r4["d"] == 3, r4

    # Negative test: broken CSS orthogonality
    try:
        verify_code({"type": "css", "n": 4, "Hx": [[1, 1, 1, 0]], "Hz": [[1, 0, 0, 1]]}, exact_dist=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Failed to reject non-commuting CSS matrices")

    print("SELF_TEST_PASS Steane=[[7,1,3]] Shor=[[9,1,3]] CSS=[[4,2,2]] Symplectic=[[5,1,3]] neg=REJECTED")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify binary CSS/symplectic quantum stabilizer codes.")
    parser.add_argument("input_json", nargs="?", help="Path to code JSON file")
    parser.add_argument("--exact-dist", action="store_true", help="Run exact Gray-code minimum distance check")
    parser.add_argument("--max-enum-dim", type=int, default=20, help="Max dim(S)+dim(L) for exact enumeration")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if not args.input_json:
        parser.error("Provide input_json or --self-test")
    data = json.loads(Path(args.input_json).read_text())
    res = verify_code(data, exact_dist=args.exact_dist, max_enum_dim=args.max_enum_dim)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
