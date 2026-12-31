#!/usr/bin/env python3
"""Standalone zero-dependency cold verifier for quantum-codes-distance-records v3.0.0."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
import verify as vmod  # noqa: E402
import closure_check as cc  # noqa: E402


def build_basis_int(masks: list[int]) -> dict[int, int]:
    b: dict[int, int] = {}
    for x in masks:
        while x:
            p = x.bit_length() - 1
            if p in b:
                x ^= b[p]
            else:
                b[p] = x
                break
    return b


def in_span_int(basis: dict[int, int], v: int) -> bool:
    x = v
    while x:
        p = x.bit_length() - 1
        if p in basis:
            x ^= basis[p]
        else:
            return False
    return True


def abc_dominates(q: tuple[int, int, int], p: tuple[int, int, int]) -> bool:
    if q == p or q[2] < p[2]:
        return False
    dd = q[2] - p[2]
    return p[0] >= q[0] - dd and p[1] <= q[1] + dd


def rows_to_masks(mat: list[list[int]], n: int) -> list[int]:
    out = []
    for row in mat:
        m = 0
        for i, v in enumerate(row):
            if v:
                m ^= 1 << i
        out.append(m)
    return out


def parse_txt_H(txt_path: Path) -> tuple[int, int, list[list[int]]]:
    lines = txt_path.read_text().strip().splitlines()
    r, n = map(int, lines[0].split())
    assert len(lines) == r + 1, f"{txt_path}: expected {r+1} lines, got {len(lines)}"
    H = []
    for ln in lines[1:]:
        xs, zs = ln.split()
        assert len(xs) == n and len(zs) == n
        H.append([int(c) for c in xs] + [int(c) for c in zs])
    return r, n, H


def exact_css_invariant(d_obj: dict[str, Any]) -> tuple:
    hx_s = [frozenset(i for i, v in enumerate(row) if v) for row in d_obj["Hx"]]
    hz_s = [frozenset(i for i, v in enumerate(row) if v) for row in d_obj["Hz"]]

    def side_inv(A: list[frozenset[int]], B: list[frozenset[int]]) -> tuple:
        a0 = A[0]
        cnt2: Counter[Any] = Counter()
        nbrs: list[tuple[int, int]] = []
        for i in range(1, len(A)):
            ai = A[i]
            oa = len(a0 & ai)
            if not oa:
                continue
            nbrs.append((i, oa))
            s_xor = a0 ^ ai
            cnt2[(oa, tuple(sorted(len(s_xor & b) for b in B if s_xor & b)))] += 1
        cnt3: Counter[Any] = Counter()
        for p in range(len(nbrs)):
            i, o0i = nbrs[p]
            for q in range(p + 1, len(nbrs)):
                j, o0j = nbrs[q]
                oij = len(A[i] & A[j])
                if oij:
                    cnt3[tuple(sorted((o0i, o0j, oij)))] += 1
        return (tuple(sorted(cnt2.items())), tuple(sorted(cnt3.items())))

    sx, sz = side_inv(hx_s, hz_s), side_inv(hz_s, hx_s)
    return min((sx, sz), (sz, sx))


def main() -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    # 1. verify.py --self-test
    st = subprocess.run([sys.executable, "-B", str(ROOT / "verify.py"), "--self-test"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert st.returncode == 0 and "SELF_TEST_PASS" in st.stdout, st.stdout + st.stderr

    # 2. Track A: 250 consolidated codes + witnesses + ABC nondomination + exact closures
    ta = json.loads((ROOT / "track_a/track_a_250_ledger.json").read_text())
    recs = ta["records"]
    assert len(recs) == 250, len(recs)
    pts: list[tuple[int, int, int]] = []
    wit_a_ok = 0
    for rec in recs:
        n, k, D = int(rec["n"]), int(rec["k"]), int(rec["D"])
        r, tn, H = parse_txt_H(ROOT / rec["matrix_file"])
        assert tn == n and r == n - k
        vr = vmod.verify_code({"type": "symplectic", "n": n, "H": H}, exact_dist=False)
        assert vr["status"] == "EXACT_QEC_PASS" and vr["n"] == n and vr["k"] == k and vr["rank"] == r, rec["id"]

        wit = rec["witness"]
        assert len(wit) == n and set(wit).issubset({"I", "X", "Y", "Z"}) and sum(1 for c in wit if c != "I") == D, rec["id"]
        wx = sum(1 << i for i, ch in enumerate(wit) if ch in ("X", "Y"))
        wz = sum(1 << i for i, ch in enumerate(wit) if ch in ("Z", "Y"))
        rows_int = []
        for row in H:
            rx = sum(1 << i for i in range(n) if row[i])
            rz = sum(1 << i for i in range(n) if row[n + i])
            assert (((rx & wz) ^ (rz & wx)).bit_count() & 1) == 0, rec["id"]
            rows_int.append(rx | (rz << n))
        basis = build_basis_int(rows_int)
        assert len(basis) == r and not in_span_int(basis, wx | (wz << n)), rec["id"]
        wit_a_ok += 1
        pts.append((n, k, D))

    assert len(set(pts)) == 250
    by_D = {str(d): c for d, c in sorted(Counter(p[2] for p in pts).items())}
    assert by_D == {"8": 42, "9": 61, "10": 67, "11": 47, "12": 33}, by_D
    dom_a = [p for p in pts if any(abc_dominates(q, p) for q in pts)]
    assert not dom_a, f"Track A dominated: {dom_a}"

    best_ct, _, best_g = cc.load_baseline()
    girard_raised: dict[tuple[int, int], int] = {}
    with open(ROOT / "baselines/girard_raised_entries.csv", newline="") as gf:
        for row in csv.DictReader(gf):
            nk = (int(row["n"]), int(row["k"]))
            girard_raised[nk] = max(girard_raised.get(nk, 0), int(row["new_lower"]))
    gir_conflicts = [(n, k, D) for n, k, D in pts if (n, k) in girard_raised and D <= girard_raised[(n, k)]]
    assert not gir_conflicts, f"Girard conflicts: {gir_conflicts}"

    ag = cc.close_with_ours(best_g, pts)
    act_abc = cc.close_with_ours(best_ct, pts)
    act_ab = cc.close_ab_only(best_ct, pts)
    rg = sum(1 for nk, v in ag.items() if nk[1] >= 1 and v > best_g.get(nk, 0))
    rct_abc = sum(1 for nk, v in act_abc.items() if nk[1] >= 1 and v > best_ct.get(nk, 0))
    rct_ab = sum(1 for nk, v in act_ab.items() if nk[1] >= 1 and v > best_ct.get(nk, 0))
    assert (rg, rct_abc, rct_ab) == (538, 1779, 1681), (rg, rct_abc, rct_ab)

    # 3. Track B: 34 CSS matrices + 68/68 witnesses + 18/18 iso + 26 dual+ + 0/248 dominators
    tb = json.loads((ROOT / "track_b/track_b_ledger.json").read_text())
    codes_b = tb["codes"]
    assert len(codes_b) == 34, len(codes_b)

    sota = json.loads((ROOT / "baselines/sota_all178.json").read_text())["codes_w6_w8"]
    arx1 = json.loads((ROOT / "baselines/arxiv_2606_17268_triples.json").read_text())["triples"]
    arx2 = json.loads((ROOT / "baselines/arxiv_2609_06572_triples.json").read_text())["triples"]
    assert (len(sota), len(arx1), len(arx2)) == (178, 40, 30)
    all_base = list(sota) + list(arx1) + list(arx2)

    wit_b_ok = 0
    dom_b = 0
    dual_unique: set[str] = set()
    rref_only: list[str] = []
    r12_invs: set[tuple] = set()
    r12_cnt = 0

    for c in codes_b:
        cid = c["id"]
        n, k, d_lb, w = int(c["n"]), int(c["k"]), int(c["d_lb"]), int(c["w"])
        assert w <= 8
        data = json.loads((ROOT / c["matrix_file"]).read_text())
        vr = vmod.verify_code({"type": "css", "n": n, "Hx": data["Hx"], "Hz": data["Hz"]}, exact_dist=False)
        assert vr["status"] == "EXACT_QEC_PASS" and vr["n"] == n and vr["k"] == k, cid
        assert vr["max_check_weight_x"] <= 8 and vr["max_check_weight_z"] <= 8, cid

        hx = rows_to_masks(data["Hx"], n)
        hz = rows_to_masks(data["Hz"], n)
        for side, chk, stab in [("X", hz, hx), ("Z", hx, hz)]:
            sp = c["witnesses"][side]["supp"]
            wt = int(c["witnesses"][side]["wt"])
            assert len(sp) == len(set(sp)) == wt and wt == int(c["d_ub"]), (cid, side)
            v = sum(1 << q for q in sp)
            assert all(((v & row).bit_count() & 1) == 0 for row in chk), (cid, side)
            assert not in_span_int(build_basis_int(stab), v), (cid, side)
            wit_b_ok += 1

        for b in all_base:
            bn, bk, bd = int(b["n"]), int(b["k"]), int(b["d"])
            if bd >= d_lb and n >= bn - (bd - d_lb) and k <= bk + (bd - d_lb):
                dom_b += 1

        if c["batch"] == "r12":
            r12_cnt += 1
            r12_invs.add((n, k, exact_css_invariant(data)))
        if c["is_duplicate_of"] is None:
            if c["cert_tier"] in ("dual_certified", "triple_certified", "quad_certified") and int(c["n_cert_engines"]) >= 2:
                dual_unique.add(cid)
            elif c["cert_tier"] == "single_engine_rref_only":
                rref_only.append(cid)

    assert wit_b_ok == 68, wit_b_ok
    assert dom_b == 0, dom_b
    assert r12_cnt == 18 and len(r12_invs) == 18, (r12_cnt, len(r12_invs))
    assert len(dual_unique) == 26, len(dual_unique)
    assert sorted(rref_only) == ["r12_c034", "r12_c036", "r12_c037", "r12_c038", "r12_c039", "r12_c040"], rref_only

    summary = {
        "status": "PASS",
        "verify_self_test": "SELF_TEST_PASS",
        "track_a_codes_verified": len(recs),
        "track_a_witnesses_verified": f"{wit_a_ok}/250",
        "track_a_by_D": by_D,
        "track_a_raised_ct_plus_girard_ab": rg,
        "track_a_raised_ct_abc": rct_abc,
        "track_a_raised_ct_ab_only": rct_ab,
        "track_b_entries_verified": len(codes_b),
        "track_b_witnesses_verified": f"{wit_b_ok}/68",
        "track_b_dual_certified_unique_classes": len(dual_unique),
        "track_b_rref_only_disclosed": len(rref_only),
        "track_b_r12_non_isomorphic": f"{len(r12_invs)}/{r12_cnt}",
        "track_b_dominators_vs_248_baselines": dom_b,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
