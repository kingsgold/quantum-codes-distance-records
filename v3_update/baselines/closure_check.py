#!/usr/bin/env python3
"""Standalone ABC / AB-only table closure helper for F_4 quantum stabilizer codes (n <= 256)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def _abc_close(table: dict[tuple[int, int], int]) -> dict[tuple[int, int], int]:
    cur = dict(table)
    changed = True
    while changed:
        changed = False
        for n in range(1, 257):
            for k in range(1, n + 1):
                d = cur.get((n, k), 0)
                if d <= 0:
                    continue
                if n < 256 and d > cur.get((n + 1, k), 0):
                    cur[(n + 1, k)] = d
                    changed = True
                if k >= 2 and d > cur.get((n, k - 1), 0):
                    cur[(n, k - 1)] = d
                    changed = True
                if n >= 2 and d >= 2 and k + 1 <= n - 1 and d - 1 > cur.get((n - 1, k + 1), 0):
                    cur[(n - 1, k + 1)] = d - 1
                    changed = True
    return cur


def load_baseline() -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    ct = json.loads((BASE / "codetables_q4_1_256.json").read_text())["bounds"]
    with open(BASE / "girard_direct.csv", newline="") as f:
        gd = list(csv.DictReader(f))
    best_ct: dict[tuple[int, int], int] = {}
    upper_ct: dict[tuple[int, int], int] = {}
    for ns, kd in ct.items():
        n = int(ns)
        for ks, v in kd.items():
            best_ct[(n, int(ks))] = int(v[0])
            upper_ct[(n, int(ks))] = int(v[1])
    best_g = dict(best_ct)
    for r in gd:
        nk = (int(r["n"]), int(r["k"]))
        best_g[nk] = max(best_g.get(nk, 0), int(r["d"]))
    best_g = _abc_close(best_g)
    return best_ct, upper_ct, best_g


def close_with_ours(base: dict[tuple[int, int], int], ours: list[tuple[int, int, int]]) -> dict[tuple[int, int], int]:
    cur = dict(base)
    for n0, k0, d0 in ours:
        cur[(n0, k0)] = max(cur.get((n0, k0), 0), d0)
    return _abc_close(cur)


def close_ab_only(base: dict[tuple[int, int], int], ours: list[tuple[int, int, int]]) -> dict[tuple[int, int], int]:
    cur = dict(base)
    for n0, k0, d0 in ours:
        for n in range(n0, 257):
            for k in range(1, k0 + 1):
                if d0 > cur.get((n, k), 0):
                    cur[(n, k)] = d0
    return cur
