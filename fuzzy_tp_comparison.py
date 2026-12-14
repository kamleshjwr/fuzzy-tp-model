#!/usr/bin/env python3
"""
Choosing the Right Model under Uncertainty:
A Comparison of Classical and Fuzzy Approaches to the Transportation Problem
(Kumar, Sharma & Sikhwal) -- reference implementation of the methodology.

What this script does
---------------------
Section 3  Models
    P1'  classical model with most likely values (= ranking with mean of maxima)
    P3   ranking model with five ranking functions (MOM, Yager, GMI, magnitude, centroid)
    P4   fully fuzzy model (Kumar & Kaur, 2011), equality-constrained, fuzzy plan
    P5   alpha-cut model: 2 LPs per alpha level (Proposition 1), alpha = 0, 0.1, ..., 1
    IBFS rules NWCM, LCM, VAM, RAM and the MODI optimality method
Section 3.4  Measures M1-M7 and the instance labels rho, sigma, tau
    M1 ranked cost, M2 relative gap, M3 realised regret (schemes S1 and S2),
    M4 spread, M5 cost sensitivity, M6 plan stability, M7 CPU time
Section 4  Experimental design
    4.1 illustrative example (Pandian & Natarajan, 2010; Isbilen Yucel, 2024)
    4.2 random instances: 4 sizes x 3 rho x 2 dispersions x 5 replications = 120

Usage
-----
    python fuzzy_tp_comparison.py example                 # Section 5.1 only (seconds)
    python fuzzy_tp_comparison.py experiment              # Section 5.2 (full run)
    python fuzzy_tp_comparison.py all --out results
    python fuzzy_tp_comparison.py experiment --scenarios 200 --reps 2   # quick test

Outputs (in --out, default "results"):
    example_report.txt                Section 5.1 (Table 7, fuzzy cost, P4, P5, regret)
    instances.csv                     one row per random instance, every measure
    summary_tables.txt                Tables 8-13 and the other summaries of Section 5.2

Requirements: Python 3.9+, numpy, scipy (HiGHS via scipy.optimize.linprog), pandas.
All random numbers come from fixed seeds, so every run reproduces the same results.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

TOL = 1e-9
BASE_SEED = 20261214

# =============================================================================
# 1. Fuzzy numbers (Section 3.2)
#    A trapezoidal fuzzy number is stored as the last axis of an array:
#    (a1, a2, a3, a4). A triangular number (a1, a2, a3) is stored as (a1, a2, a2, a3).
# =============================================================================


def tri(a1, a2, a3):
    """Triangular fuzzy number (a1, a2, a3) as a trapezoid (a1, a2, a2, a3)."""
    return np.array([a1, a2, a2, a3], dtype=float)


def alpha_cut(A, alpha):
    """Definition 3: [a1 + alpha (a2 - a1), a4 - alpha (a4 - a3)]."""
    A = np.asarray(A, float)
    lo = A[..., 0] + alpha * (A[..., 1] - A[..., 0])
    hi = A[..., 3] - alpha * (A[..., 3] - A[..., 2])
    return lo, hi


def fuzzy_cost(C, x):
    """Fuzzy cost of a crisp plan x (Definition 2): sum_ij c~_ij x_ij, component-wise."""
    return np.einsum("ijk,ij->k", C, x)


# ---- Ranking functions (Table 2) -------------------------------------------


def r_mom(A):
    """Mean of maxima (a2 + a3)/2 -- the 'most likely value' of the classical model."""
    A = np.asarray(A, float)
    return (A[..., 1] + A[..., 2]) / 2


def r_yager(A):
    """Yager's area index = robust ranking = signed distance: (a1+a2+a3+a4)/4."""
    return np.asarray(A, float).sum(-1) / 4


def r_gmi(A):
    """Graded mean integration (Chen & Hsieh, 1999): (a1+2a2+2a3+a4)/6."""
    A = np.asarray(A, float)
    return (A[..., 0] + 2 * A[..., 1] + 2 * A[..., 2] + A[..., 3]) / 6


def r_magnitude(A):
    """Magnitude ranking (Pandian & Natarajan, 2010): (a1+5a2+5a3+a4)/12."""
    A = np.asarray(A, float)
    return (A[..., 0] + 5 * A[..., 1] + 5 * A[..., 2] + A[..., 3]) / 12


def r_centroid(A):
    """Centroid of a trapezoid; reduces to (a1+a2+a4)/3 for a triangle. Not linear."""
    A = np.asarray(A, float)
    a1, a2, a3, a4 = (A[..., k] for k in range(4))
    num = (a3**2 + a4**2 + a3 * a4) - (a1**2 + a2**2 + a1 * a2)
    den = 3 * (a3 + a4 - a1 - a2)
    safe = np.where(np.abs(den) > TOL, den, 1.0)
    return np.where(np.abs(den) > TOL, num / safe, a2)  # crisp number -> itself


RANKINGS = {
    "MOM": r_mom,  # classical benchmark P1'
    "Magnitude": r_magnitude,
    "GMI": r_gmi,
    "Yager": r_yager,
    "Centroid": r_centroid,
}

# =============================================================================
# 2. Crisp transportation problem P1 solved as an LP with HiGHS (Section 4.3)
# =============================================================================


class InfeasibleError(Exception):
    pass


class TPSolver:
    """min sum c_ij x_ij  s.t.  sum_j x_ij <= a_i,  sum_i x_ij >= b_j,  x >= 0.

    When the problem is balanced both constraint sets are written as equalities.
    The constraint matrix is built once, so the same object can solve many
    cost scenarios (the 'hindsight' problems of measure M3) quickly.
    """

    def __init__(self, a, b):
        self.a = np.asarray(a, float)
        self.b = np.asarray(b, float)
        self.m, self.n = len(self.a), len(self.b)
        m, n = self.m, self.n
        rows = sparse.kron(sparse.eye(m), np.ones((1, n)), format="csr")
        cols = sparse.kron(np.ones((1, m)), sparse.eye(n), format="csr")
        sa, sb = self.a.sum(), self.b.sum()
        if sa < sb - 1e-9 * max(1.0, sb):
            raise InfeasibleError(f"total supply {sa:g} < total demand {sb:g}")
        self.balanced = abs(sa - sb) <= 1e-9 * max(1.0, sa)
        if self.balanced:
            self.kw = dict(A_eq=sparse.vstack([rows, cols], format="csr"),
                           b_eq=np.concatenate([self.a, self.b]))
        else:
            self.kw = dict(A_ub=sparse.vstack([rows, -cols], format="csr"),
                           b_ub=np.concatenate([self.a, -self.b]))

    def solve(self, c):
        res = linprog(np.asarray(c, float).ravel(), bounds=(0, None),
                      method="highs", **self.kw)
        if res.status != 0:
            raise InfeasibleError(res.message)
        return res.x.reshape(self.m, self.n), res.fun

    def value(self, c):
        return self.solve(c)[1]


# =============================================================================
# 3. IBFS rules (NWCM, LCM, VAM, RAM) and MODI (Section 3.1)
#    Used for the IBFS-quality measure (M2, Table 13) and for the example (Table 7).
# =============================================================================


def balance(cost, a, b):
    """Add a zero-cost dummy destination or source if the problem is unbalanced."""
    cost = np.asarray(cost, float)
    a = np.asarray(a, float).copy()
    b = np.asarray(b, float).copy()
    sa, sb = a.sum(), b.sum()
    if sa > sb + TOL:
        cost = np.hstack([cost, np.zeros((cost.shape[0], 1))])
        b = np.append(b, sa - sb)
    elif sb > sa + TOL:
        cost = np.vstack([cost, np.zeros((1, cost.shape[1]))])
        a = np.append(a, sb - sa)
    return cost, a, b


def _ibfs(cost, a, b, choose):
    """Generic allocation loop shared by the four rules.

    Exactly one row or column is crossed out per allocation (both only at the very
    end), so the result always has m + n - 1 basic cells forming a spanning tree;
    degenerate basic cells carry zero flow. This basis is what MODI needs.
    """
    cost, s, d = balance(cost, a, b)
    m, n = cost.shape
    x = np.zeros((m, n))
    rows, cols = list(range(m)), list(range(n))
    basis = []
    scale = max(1.0, s.sum())
    while rows and cols:
        i, j = choose(cost, s, d, rows, cols)
        q = min(s[i], d[j])
        x[i, j] += q
        basis.append((i, j))
        s[i] -= q
        d[j] -= q
        if len(rows) == 1 and len(cols) == 1:
            break
        row_done = s[i] <= TOL * scale
        col_done = d[j] <= TOL * scale
        if row_done and col_done:
            if len(rows) > 1:
                rows.remove(i)
                d[j] = 0.0
            else:
                cols.remove(j)
                s[i] = 0.0
        elif row_done:
            rows.remove(i)
        else:
            cols.remove(j)
    return x, basis, cost


def _nwcm(cost, s, d, rows, cols):
    return rows[0], cols[0]


def _lcm(cost, s, d, rows, cols):
    # cheapest active cell; ties -> larger possible allocation -> first in order
    best = None
    for i in rows:
        for j in cols:
            key = (round(cost[i, j], 12), -min(s[i], d[j]), i, j)
            if best is None or key < best:
                best = key
    return best[2], best[3]


def _vam(cost, s, d, rows, cols):
    # penalty = difference between the two smallest active costs in a line
    # (a line with one active cell gets its own cost as the penalty)
    def penalty(vals):
        v = np.sort(vals)
        return v[1] - v[0] if len(v) > 1 else v[0]

    cands = []
    for i in rows:
        vals = cost[i, cols]
        cands.append((penalty(vals), "r", i, vals.min()))
    for j in cols:
        vals = cost[rows, j]
        cands.append((penalty(vals), "c", j, vals.min()))
    # max penalty; ties -> line with the smaller minimum cost
    cands.sort(key=lambda t: (-round(t[0], 12), round(t[3], 12)))
    _, kind, k, _ = cands[0]
    if kind == "r":
        j = min(cols, key=lambda jj: (round(cost[k, jj], 12), -min(s[k], d[jj]), jj))
        return k, j
    i = min(rows, key=lambda ii: (round(cost[ii, k], 12), -min(s[ii], d[k]), ii))
    return i, k


def _ram(cost, s, d, rows, cols):
    # Russell: delta_ij = c_ij - U_i - V_j, U_i / V_j = largest active cost in row / column
    sub = cost[np.ix_(rows, cols)]
    U = sub.max(axis=1)
    V = sub.max(axis=0)
    delta = sub - U[:, None] - V[None, :]
    best = None
    for p, i in enumerate(rows):
        for q, j in enumerate(cols):
            key = (round(delta[p, q], 12), round(cost[i, j], 12), -min(s[i], d[j]), i, j)
            if best is None or key < best:
                best = key
    return best[3], best[4]


IBFS_RULES = {"NWCM": _nwcm, "LCM": _lcm, "VAM": _vam, "RAM": _ram}


def ibfs(cost, a, b, rule):
    """Initial basic feasible solution by the named rule. Returns (x, basis, cost, Z)."""
    x, basis, c = _ibfs(cost, a, b, IBFS_RULES[rule])
    return x, basis, c, float((c * x).sum())


def modi(cost, x, basis, max_iter=10_000):
    """MODI (u-v) method: improve a basic feasible solution to optimality.

    Returns (x, total cost, iterations). Works with degenerate bases.
    """
    cost = np.asarray(cost, float)
    x = x.copy()
    basis = list(basis)
    m, n = cost.shape
    for it in range(max_iter):
        # adjacency of the basis tree: row node i, column node m + j
        adj = {k: [] for k in range(m + n)}
        for (i, j) in basis:
            adj[i].append(m + j)
            adj[m + j].append(i)
        # dual variables u_i + v_j = c_ij on basic cells (u_0 = 0)
        pot = np.full(m + n, np.nan)
        pot[0] = 0.0
        stack = [0]
        while stack:
            k = stack.pop()
            for nb in adj[k]:
                if np.isnan(pot[nb]):
                    i, j = (k, nb - m) if k < m else (nb, k - m)
                    pot[nb] = cost[i, j] - pot[k]
                    stack.append(nb)
        u, v = pot[:m], pot[m:]
        red = cost - u[:, None] - v[None, :]
        for (i, j) in basis:
            red[i, j] = np.inf
        i0, j0 = np.unravel_index(np.argmin(red), red.shape)
        if red[i0, j0] >= -1e-9:
            return x, float((cost * x).sum()), it
        # path in the tree from row i0 to column j0 -> closed loop with (i0, j0)
        prev = {i0: None}
        queue = [i0]
        while queue:
            k = queue.pop(0)
            if k == m + j0:
                break
            for nb in adj[k]:
                if nb not in prev:
                    prev[nb] = k
                    queue.append(nb)
        path = [m + j0]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        path.reverse()  # i0 -> ... -> m + j0
        cells = []
        for p in range(len(path) - 1):
            k1, k2 = path[p], path[p + 1]
            cells.append((k1, k2 - m) if k1 < m else (k2, k1 - m))
        minus = cells[0::2]  # cells adjacent to the entering cell lose flow
        plus = cells[1::2]
        theta = min(x[c] for c in minus)
        leaving = next(c for c in minus if abs(x[c] - theta) <= 1e-12)
        for c in minus:
            x[c] -= theta
        for c in plus:
            x[c] += theta
        x[i0, j0] += theta
        basis.remove(leaving)
        basis.append((i0, j0))
    raise RuntimeError("MODI did not converge")


# =============================================================================
# 4. Fully fuzzy model P4 (Route B) and alpha-cut model P5 (Route C)
# =============================================================================


def is_valid_fuzzy(v):
    """Non-negative and non-decreasing in the components."""
    v = np.asarray(v, float)
    return v[0] >= -TOL and np.all(np.diff(v) >= -TOL)


def solve_fully_fuzzy(C, A, B, weights=(0.25, 0.25, 0.25, 0.25)):
    """P4 (Kumar & Kaur, 2011): fuzzy plan x~_ij = (x1, x2, x3, x4).

    min R(sum c1 x1, sum c2 x2, sum c3 x3, sum c4 x4), R linear (default Yager)
    s.t. sum_j x^k_ij = a^k_i, sum_i x^k_ij = b^k_j (k = 1..4), 0 <= x1 <= x2 <= x3 <= x4.
    Returns a dict; status 'infeasible' with a reason if Remark 2 applies.
    """
    C = np.asarray(C, float)
    A = np.asarray(A, float).copy()
    B = np.asarray(B, float).copy()
    m, n, _ = C.shape
    sa, sb = A.sum(0), B.sum(0)
    dummy = None
    if not np.allclose(sa, sb, atol=1e-9):
        need = sb - sa  # supply a dummy source would need
        if is_valid_fuzzy(need):
            A = np.vstack([A, need])
            C = np.concatenate([C, np.zeros((1, n, 4))], axis=0)
            dummy = "source"
        elif is_valid_fuzzy(-need):
            B = np.vstack([B, -need])
            C = np.concatenate([C, np.zeros((C.shape[0], 1, 4))], axis=1)
            dummy = "destination"
        else:
            return dict(status="infeasible", supply_sums=sa, demand_sums=sb,
                        reason=("component sums differ and the dummy "
                                f"{np.round(need, 6)} is not a valid fuzzy number"))
    mm, nn = C.shape[0], C.shape[1]
    N = mm * nn
    w = np.asarray(weights, float)
    obj = np.concatenate([w[k] * C[:, :, k].ravel() for k in range(4)])
    rows = sparse.kron(sparse.eye(mm), np.ones((1, nn)))
    cols = sparse.kron(np.ones((1, mm)), sparse.eye(nn))
    blk = sparse.vstack([rows, cols])
    A_eq = sparse.block_diag([blk] * 4, format="csr")
    b_eq = np.concatenate([np.concatenate([A[:, k], B[:, k]]) for k in range(4)])
    eye = sparse.eye(N)
    order = [sparse.hstack([sparse.csr_matrix((N, k * N)) if k else sparse.csr_matrix((N, 0)),
                            eye, -eye,
                            sparse.csr_matrix((N, (2 - k) * N)) if k < 2 else sparse.csr_matrix((N, 0))])
             for k in range(3)]
    A_ub = sparse.vstack(order, format="csr")
    res = linprog(obj, A_ub=A_ub, b_ub=np.zeros(3 * N), A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, None), method="highs")
    if res.status != 0:
        return dict(status="infeasible", reason=res.message, supply_sums=sa, demand_sums=sb)
    X = res.x.reshape(4, mm, nn)[:, :m, :n]
    Cm = np.asarray(C)[:m, :n]
    Z = np.array([(Cm[:, :, k] * X[k]).sum() for k in range(4)])
    xM = (X[1] + X[2]) / 2  # implementable plan (Section 3.4)
    return dict(status="optimal", X=X, Z=Z, xM=xM, rank=float(w @ Z), dummy=dummy)


def solve_alpha_cut(C, a, b, alphas=None, A=None, B=None):
    """P5: Z^L(alpha) and Z^U(alpha) from two ordinary TPs per alpha level (Proposition 1).

    With crisp quantities (a, b) only the costs vary. If fuzzy A, B are given, the
    quantities vary as well and the condition sum a^L >= sum b^U is checked (Remark 2).
    """
    if alphas is None:
        alphas = np.round(np.linspace(0, 1, 11), 10)
    out = []
    crisp = TPSolver(a, b) if A is None else None
    for al in alphas:
        cL, cU = alpha_cut(C, al)
        if A is None:
            zl, zu = crisp.value(cL), crisp.value(cU)
            out.append((al, zl, zu, True))
            continue
        aL, aU = alpha_cut(A, al)
        bL, bU = alpha_cut(B, al)
        zl = TPSolver(aU, bL).value(cL)
        ok = aL.sum() >= bU.sum() - 1e-9
        zu = TPSolver(aL, bU).value(cU) if ok else np.nan
        out.append((al, zl, zu, ok))
    return pd.DataFrame(out, columns=["alpha", "Z_L", "Z_U", "condition_holds"])


# =============================================================================
# 5. Scenario sampling for realised regret, M3 (Section 3.4)
# =============================================================================


def sample_S1(C, S, rng):
    """S1: alpha ~ U(0,1) per cell, then the cost ~ U(alpha-cut). Mean = Yager's index."""
    C = np.asarray(C, float)
    al = rng.random((S,) + C.shape[:-1])
    lo = C[..., 0] + al * (C[..., 1] - C[..., 0])
    hi = C[..., 3] - al * (C[..., 3] - C[..., 2])
    return lo + rng.random(lo.shape) * (hi - lo)


def sample_S2(C, S, rng):
    """S2: density proportional to the membership function. Mean = centroid."""
    C = np.asarray(C, float)
    a1, a2, a3, a4 = (C[..., k] for k in range(4))
    wl, wm, wr = (a2 - a1) / 2, (a3 - a2), (a4 - a3) / 2  # areas of the three pieces
    tot = wl + wm + wr
    shape = (S,) + C.shape[:-1]
    u = rng.random(shape)
    v = rng.random(shape)
    pl = np.divide(wl, tot, out=np.zeros_like(tot), where=tot > 0)
    pm = np.divide(wm, tot, out=np.zeros_like(tot), where=tot > 0)
    left = a1 + (a2 - a1) * np.sqrt(v)
    mid = a2 + (a3 - a2) * v
    right = a4 - (a4 - a3) * np.sqrt(v)
    out = np.where(u < pl, left, np.where(u < pl + pm, mid, right))
    return np.where(tot > 0, out, a2)


SAMPLERS = {"S1": sample_S1, "S2": sample_S2}


def regret_table(C, solver, plans, S, rng):
    """Mean and 95th-percentile regret of each plan, as % of the mean hindsight optimum."""
    names = list(plans)
    X = np.stack([plans[k] for k in names])
    res = {}
    for sch, sampler in SAMPLERS.items():
        scen = sampler(C, S, rng)
        zstar = np.array([solver.value(c) for c in scen])
        reg = np.einsum("sij,kij->sk", scen, X) - zstar[:, None]
        base = zstar.mean()
        for p, k in enumerate(names):
            res[(sch, k, "mean_abs")] = reg[:, p].mean()
            res[(sch, k, "mean")] = reg[:, p].mean() / base * 100
            res[(sch, k, "p95")] = np.percentile(reg[:, p], 95) / base * 100
            res[(sch, k, "p95_abs")] = np.percentile(reg[:, p], 95)
        res[(sch, "hindsight", "mean")] = base
    return res


# =============================================================================
# 6. Instance labels: rho, sigma, tau (Section 3.4)
# =============================================================================


def labels(C):
    c0 = r_mom(C)
    rho = np.mean((C[..., 3] - C[..., 0]) / c0)
    s = (r_yager(C) - c0) / c0
    sigma = np.mean(np.abs(s))
    tau = np.sqrt(np.mean((s - s.mean()) ** 2))
    cv = c0.std() / c0.mean()
    return rho, sigma, tau, cv


# =============================================================================
# 7. Random instance generator (Section 4.2)
# =============================================================================

SIZES = [5, 10, 20, 40]
RHOS = [0.2, 0.5, 0.8]
DISPERSIONS = {"Wide": (10, 100), "Narrow": (40, 60)}


def generate_instance(m, n, rho, dispersion, rng):
    lo, hi = DISPERSIONS[dispersion]
    c0 = rng.uniform(lo, hi, (m, n))
    theta = rng.uniform(0.05, 0.95, (m, n))
    c2 = c0 * (1 - 0.1 * rho)
    c3 = c0 * (1 + 0.1 * rho)
    c1 = c2 - 0.8 * theta * rho * c0
    c4 = c3 + 0.8 * (1 - theta) * rho * c0
    C = np.stack([c1, c2, c3, c4], axis=-1)
    b0 = rng.uniform(20, 100, n)
    B = np.outer(b0, [0.85, 0.95, 1.05, 1.15])
    w = rng.uniform(0.5, 1.5, m)
    w /= w.sum()
    A = np.outer(w, B.sum(0))  # balanced in every component
    return C, A, B


def scale_spread(C, lam):
    """M5/M6: every component pulled to / pushed from the most likely value by lambda."""
    c0 = r_mom(C)[..., None]
    return c0 + lam * (C - c0)


def timed(fn, runs):
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return float(np.mean(t)) * 1000  # ms


# =============================================================================
# 8. Illustrative example (Sections 4.1 and 5.1)
# =============================================================================

EX_C = np.array([
    [[1, 2, 3, 4], [1, 3, 4, 6], [9, 11, 12, 14], [5, 7, 8, 11]],
    [[0, 1, 2, 4], [-1, 0, 1, 2], [5, 6, 7, 8], [0, 1, 2, 3]],
    [[3, 5, 6, 8], [5, 8, 9, 12], [12, 15, 16, 19], [7, 9, 10, 12]],
], dtype=float)
EX_A = np.array([[1, 6, 7, 12], [0, 1, 2, 3], [5, 10, 12, 17]], dtype=float)
EX_B = np.array([[5, 7, 8, 10], [1, 5, 6, 10], [1, 3, 4, 6], [1, 2, 3, 4]], dtype=float)


def run_example(out_dir, S=1000):
    lines = []
    p = lines.append
    p("ILLUSTRATIVE EXAMPLE (Pandian & Natarajan, 2010; base study Isbilen Yucel, 2024)")
    p("=" * 78)

    # ---- Table 7: IBFS costs under each ranking -------------------------------
    variants = {}
    mag = r_magnitude(EX_C)
    printed = mag.copy()
    printed[0, 3], printed[1, 0] = 7.5, 1.5  # rounded values of the base study's table
    variants["Magnitude, printed table"] = (printed, r_magnitude(EX_A), r_magnitude(EX_B))
    variants["Magnitude, exact"] = (mag, r_magnitude(EX_A), r_magnitude(EX_B))
    for name in ["MOM", "Yager", "GMI", "Centroid"]:
        R = RANKINGS[name]
        label = "MOM (classical P1')" if name == "MOM" else name
        variants[label] = (R(EX_C), R(EX_A), R(EX_B))

    p("\nRanked supplies (magnitude): " + str(np.round(r_magnitude(EX_A), 4)))
    p("Ranked demands  (magnitude): " + str(np.round(r_magnitude(EX_B), 4)))
    p("\nTable 7. IBFS costs under each ranking")
    p(f"{'Ranking':30s}{'NWCM':>10s}{'LCM':>10s}{'VAM':>10s}{'RAM':>10s}{'MODI opt':>10s}{'LP opt':>10s}")
    p(f"{'Base study (reported)':30s}{138.75:>10.2f}{134.5:>10.2f}{123.5:>10.2f}{121:>10.2f}{'n/r':>10s}{'':>10s}")
    rows7 = []
    for label, (c, a, b) in variants.items():
        vals = {}
        for rule in IBFS_RULES:
            x, basis, cb, z = ibfs(c, a, b, rule)
            vals[rule] = z
            if rule == "RAM":
                _, zopt, iters = modi(cb, x, basis)
                vals["MODI"] = zopt
                vals["RAM_MODI_iters"] = iters
        vals["LP"] = TPSolver(a, b).value(c)
        rows7.append(dict(ranking=label, **vals))
        p(f"{label:30s}{vals['NWCM']:>10.2f}{vals['LCM']:>10.2f}{vals['VAM']:>10.2f}"
          f"{vals['RAM']:>10.2f}{vals['MODI']:>10.2f}{vals['LP']:>10.2f}")
    p("MODI iterations needed after RAM: "
      + ", ".join(f"{r['ranking']}={r['RAM_MODI_iters']}" for r in rows7))

    # ---- optimal plan and its fuzzy cost -------------------------------------
    a0, b0 = r_mom(EX_A), r_mom(EX_B)
    solver = TPSolver(a0, b0)
    plans = {}
    for name, R in RANKINGS.items():
        plans[name], _ = solver.solve(R(EX_C))
    same = all(np.allclose(plans[k], plans["MOM"], atol=1e-7) for k in plans)
    x = plans["Yager"]
    Z = fuzzy_cost(EX_C, x)
    p(f"\nAll five rankings give the same plan: {same}")
    p("Optimal plan (rows S1-S3, columns D1-D4):")
    p(str(np.round(x, 4)))
    p(f"Fuzzy cost Z~ = {tuple(float(v) for v in np.round(Z, 4))},  Yager rank = {r_yager(Z):.4f}")
    p(f"Symmetric cost cells: {int(np.sum(np.isclose(r_yager(EX_C), r_mom(EX_C))))} of 12")

    # ---- fully fuzzy model P4 ------------------------------------------------
    p4 = solve_fully_fuzzy(EX_C, EX_A, EX_B)
    p("\nFully fuzzy model P4: " + p4["status"])
    p(f"  component sums of supply = {p4.get('supply_sums')}, of demand = {p4.get('demand_sums')}")
    if p4["status"] != "optimal":
        p("  reason: " + str(p4["reason"]))

    # ---- alpha-cut model P5 --------------------------------------------------
    p5 = solve_alpha_cut(EX_C, a0, b0)
    p("\nAlpha-cut model P5 (cost uncertainty only, crisp most likely quantities):")
    p(p5.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    p5f = solve_alpha_cut(EX_C, a0, b0, A=EX_A, B=EX_B)
    p("\nP5 with fuzzy supplies and demands as well (Remark 2): condition "
      "sum a^L >= sum b^U holds at alpha = "
      + str(list(p5f.loc[p5f.condition_holds, 'alpha'].round(2))))

    # ---- realised regret -----------------------------------------------------
    rng = np.random.default_rng(BASE_SEED)
    reg = regret_table(EX_C, solver, {"all models": x}, S, rng)
    p(f"\nRealised regret of the common plan ({S} scenarios per scheme):")
    for sch in SAMPLERS:
        p(f"  {sch}: mean = {reg[(sch, 'all models', 'mean_abs')]:.2f} "
          f"({reg[(sch, 'all models', 'mean')]:.2f}% of hindsight optimum), "
          f"95th percentile = {reg[(sch, 'all models', 'p95_abs')]:.2f}")

    text = "\n".join(lines)
    print(text)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "example_report.txt"), "w") as f:
        f.write(text + "\n")
    pd.DataFrame(rows7).to_csv(os.path.join(out_dir, "example_table7.csv"), index=False)
    p5.to_csv(os.path.join(out_dir, "example_alpha_cut.csv"), index=False)
    return text


# =============================================================================
# 9. Computational study: one random instance (Section 5.2)
# =============================================================================

MODELS = ["MOM", "Magnitude", "GMI", "Yager", "Centroid", "P4"]
LAMBDAS = [0.5, 1.5, 2.0]


def run_instance(spec):
    size, rho, disp, rep, S, timing_runs = spec
    seed = np.random.SeedSequence([BASE_SEED, size, int(round(rho * 10)),
                                   0 if disp == "Wide" else 1, rep])
    rng = np.random.default_rng(seed)
    m = n = size
    C, A, B = generate_instance(m, n, rho, disp, rng)
    a, b = r_mom(A), r_mom(B)  # supply/demand symmetric -> every ranking agrees
    solver = TPSolver(a, b)
    row = dict(size=size, rho=rho, dispersion=disp, rep=rep)
    row["rho_hat"], row["sigma"], row["tau"], row["cv"] = labels(C)

    # ---- solve every model ---------------------------------------------------
    plans = {}
    for name, R in RANKINGS.items():
        plans[name], _ = solver.solve(R(C))
    p4 = solve_fully_fuzzy(C, A, B)
    if p4["status"] != "optimal":
        raise RuntimeError("P4 infeasible on a random instance: " + str(p4.get("reason")))
    plans["P4"] = p4["xM"]
    p5 = solve_alpha_cut(C, a, b)

    # ---- M1 ranked cost and M2 relative gap ----------------------------------
    rank = {k: r_yager(fuzzy_cost(C, x)) for k, x in plans.items()}
    for k in MODELS:
        row[f"M1_{k}"] = rank[k]
        row[f"M2_{k}"] = (rank[k] - rank["MOM"]) / rank["MOM"] * 100

    # ---- M3 realised regret --------------------------------------------------
    reg = regret_table(C, solver, plans, S, rng)
    for sch in SAMPLERS:
        for k in MODELS:
            row[f"M3_{sch}_{k}"] = reg[(sch, k, "mean")]
            row[f"M3p95_{sch}_{k}"] = reg[(sch, k, "p95")]

    # ---- M4 spread (relative to the plan's expected cost) -------------------
    for k in MODELS[:-1]:
        Z = fuzzy_cost(C, plans[k])
        row[f"M4_{k}"] = (Z[3] - Z[0]) / r_yager(Z) * 100
    row["M4_P4"] = (p4["Z"][3] - p4["Z"][0]) / r_yager(p4["Z"]) * 100
    z0 = p5.iloc[0]
    row["M4_P5_alpha0"] = (z0.Z_U - z0.Z_L) / rank["Yager"] * 100

    # ---- M5 sensitivity and M6 stability ------------------------------------
    total = b.sum()
    for lam in LAMBDAS:
        Cl = scale_spread(C, lam)
        new = {k: solver.solve(R(Cl))[0] for k, R in RANKINGS.items()}
        new["P4"] = solve_fully_fuzzy(Cl, A, B)["xM"]
        for k in MODELS:
            r1 = rank[k]
            rl = r_yager(fuzzy_cost(Cl, new[k]))
            row[f"M5_{lam}_{k}"] = abs(rl - r1) / r1 * 100
            row[f"M6_{lam}_{k}"] = np.abs(new[k] - plans[k]).sum() / (2 * total) * 100

    # ---- M7 CPU time (ms per solve, ranking / alpha-cut steps included) ------
    row["M7_Classical"] = timed(lambda: solver.solve(r_mom(C)), timing_runs)
    row["M7_Yager"] = timed(lambda: solver.solve(r_yager(C)), timing_runs)
    row["M7_P4"] = timed(lambda: solve_fully_fuzzy(C, A, B), timing_runs)
    row["M7_P5"] = timed(lambda: solve_alpha_cut(C, a, b), max(1, timing_runs * 3 // 10))

    # ---- IBFS quality on the classical data (M2, Table 13) ------------------
    c0 = r_mom(C)
    zopt = solver.value(c0)
    for rule in IBFS_RULES:
        t0 = time.perf_counter()
        x, basis, cb, z = ibfs(c0, a, b, rule)
        row[f"IBFS_time_{rule}"] = (time.perf_counter() - t0) * 1000
        row[f"IBFS_gap_{rule}"] = (z - zopt) / zopt * 100
        if rule == "VAM":  # check: MODI from VAM must reach the LP optimum
            _, zm, _ = modi(cb, x, basis)
            row["MODI_check_gap"] = (zm - zopt) / zopt * 100
    return row


# =============================================================================
# 10. Summary tables (Section 5.2)
# =============================================================================


def summarise(df):
    out = []
    p = out.append
    fmt = lambda v: f"{v:.2f}"
    order = [("Narrow", r) for r in RHOS] + [("Wide", r) for r in RHOS]
    names = {"MOM": "Classical(MOM)", "Magnitude": "Magnitude", "GMI": "GMI",
             "Yager": "Yager", "Centroid": "Centroid", "P4": "P4"}

    p(f"Instances: {len(df)}   scenarios per scheme: see run settings\n")
    p("Instance labels (means): " + ", ".join(
        f"{c}={df[c].mean():.4f}" for c in ["rho_hat", "sigma", "tau"]))
    for disp in DISPERSIONS:
        p(f"  CV of most likely costs, {disp}: {df[df.dispersion == disp].cv.mean():.3f}")
    for r in RHOS:
        d = df[df.rho == r]
        p(f"  rho={r}: sigma={d.sigma.mean():.4f}  tau={d.tau.mean():.4f}")

    for t, sch in [(8, "S1"), (9, "S2")]:
        p(f"\nTable {t}. Mean realised regret (% of hindsight optimum) under {sch}")
        p(f"{'Dispersion':10s}{'rho':>5s}" + "".join(f"{names[k]:>16s}" for k in MODELS))
        for disp, r in order:
            d = df[(df.dispersion == disp) & (df.rho == r)]
            vals = [d[f"M3_{sch}_{k}"].mean() for k in MODELS]
            best = int(np.argmin(vals))
            cells = "".join(f"{(fmt(v) + ('*' if i == best else '')):>16s}" for i, v in enumerate(vals))
            p(f"{disp:10s}{r:>5.1f}{cells}")
        p("(* = best in row)")

    p("\nWin counts (lowest mean regret per instance)")
    for sch in SAMPLERS:
        cols = [f"M3_{sch}_{k}" for k in MODELS]
        wins = df[cols].values.argmin(axis=1)
        counts = {MODELS[i]: int((wins == i).sum()) for i in range(len(MODELS))}
        p(f"  {sch}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
        cls = df[wins == 0]
        if len(cls):
            p(f"     classical wins by size: {cls['size'].value_counts().to_dict()}, "
              f"by dispersion: {cls['dispersion'].value_counts().to_dict()}")
    p(f"  Largest |Yager - Centroid| regret difference: "
      f"{max((df['M3_S1_Yager'] - df['M3_S1_Centroid']).abs().max(), (df['M3_S2_Yager'] - df['M3_S2_Centroid']).abs().max()):.2f} points")

    best_rank = df[[f"M3_S1_{k}" for k in ["Magnitude", "GMI", "Yager", "Centroid"]]]
    rec = ((df["M3_S1_MOM"] - df["M3_S1_Magnitude"]) /
           (df["M3_S1_MOM"] - df["M3_S1_Yager"]).replace(0, np.nan) * 100)
    p(f"  Share of the best ranking's regret reduction recovered by magnitude (S1): "
      f"{rec.groupby([df.dispersion, df.rho]).mean().min():.0f}-"
      f"{rec.groupby([df.dispersion, df.rho]).mean().max():.0f}% (setting means)")

    p("\n95th percentile of regret (% of hindsight optimum), Narrow, rho = 0.8")
    d = df[(df.dispersion == "Narrow") & (df.rho == 0.8)]
    for sch in SAMPLERS:
        p(f"  {sch}: " + ", ".join(f"{names[k]}={d[f'M3p95_{sch}_{k}'].mean():.2f}" for k in MODELS))

    p("\nTable 10. Additional regret of the classical model relative to the best ranking (points)")
    p("Best ranking = Yager under S1, centroid under S2.")
    df = df.copy()
    df["ex_S1"] = df["M3_S1_MOM"] - df["M3_S1_Yager"]
    df["ex_S2"] = df["M3_S2_MOM"] - df["M3_S2_Centroid"]
    p(f"{'Setting':24s}{'S1 mean':>10s}{'S1 max':>10s}{'S2 mean':>10s}{'S2 max':>10s}")
    for disp in ["Wide", "Narrow"]:
        for r in RHOS:
            d = df[(df.dispersion == disp) & (df.rho == r)]
            p(f"{disp + ', rho = ' + str(r):24s}{d.ex_S1.mean():>10.2f}{d.ex_S1.max():>10.2f}"
              f"{d.ex_S2.mean():>10.2f}{d.ex_S2.max():>10.2f}")
    for s in SIZES:
        d = df[df["size"] == s]
        if len(d):
            p(f"{f'{s} x {s} (all settings)':24s}{d.ex_S1.mean():>10.2f}{'':>10s}{d.ex_S2.mean():>10.2f}")

    p("\nM2. Expected (Yager-ranked) cost relative to the classical plan (%)")
    for disp, r in [("Narrow", 0.8), ("Wide", 0.2)]:
        d = df[(df.dispersion == disp) & (df.rho == r)]
        p(f"  {disp}, rho={r}: " + ", ".join(f"{names[k]}={d[f'M2_{k}'].mean():.2f}" for k in MODELS[1:]))
    p(f"  P4 vs Yager expected cost: mean |diff| = "
      f"{((df.M1_P4 - df.M1_Yager).abs() / df.M1_Yager * 100).mean():.3f}%, "
      f"max = {((df.M1_P4 - df.M1_Yager).abs() / df.M1_Yager * 100).max():.3f}%")

    p("\nM4. Spread of the fuzzy cost (% of its expected cost)")
    for disp, r in order:
        d = df[(df.dispersion == disp) & (df.rho == r)]
        p(f"  {disp:7s} rho={r}: Classical={d.M4_MOM.mean():.1f}  Yager={d.M4_Yager.mean():.1f}  "
          f"P4={d.M4_P4.mean():.1f}  P5(alpha=0)={d.M4_P5_alpha0.mean():.1f}")

    p("\nTable 11. Effect of doubling every cost spread (lambda = 2), all instances")
    p(f"{'Model':16s}{'M5 cost change (%)':>22s}{'M6 flow rerouted (%)':>24s}")
    for k in MODELS:
        p(f"{names[k]:16s}{df[f'M5_2.0_{k}'].mean():>22.2f}{df[f'M6_2.0_{k}'].mean():>24.2f}")
    d = df[df.dispersion == "Narrow"]
    p("  Narrow setting, M6 at lambda = 2: " + ", ".join(
        f"{names[k]}={d[f'M6_2.0_{k}'].mean():.1f}" for k in MODELS))
    for lam in [0.5, 1.5]:
        p(f"  lambda = {lam}: M5 " + ", ".join(f"{names[k]}={df[f'M5_{lam}_{k}'].mean():.2f}" for k in MODELS)
          + " | M6 " + ", ".join(f"{names[k]}={df[f'M6_{lam}_{k}'].mean():.2f}" for k in MODELS))

    p("\nTable 12. Mean CPU time per solve (ms)")
    p(f"{'Size':10s}{'Classical':>12s}{'Yager (P3)':>12s}{'P4':>12s}{'P5 (22 LPs)':>14s}")
    for s in SIZES:
        d = df[df["size"] == s]
        if len(d):
            p(f"{f'{s} x {s}':10s}{d.M7_Classical.mean():>12.2f}{d.M7_Yager.mean():>12.2f}"
              f"{d.M7_P4.mean():>12.2f}{d.M7_P5.mean():>14.2f}")

    p("\nTable 13. Distance of each IBFS rule from the optimum (%), classical data")
    p(f"{'Size':10s}" + "".join(f"{r:>10s}" for r in IBFS_RULES) + f"{'VAM ms':>10s}")
    for s in SIZES:
        d = df[df["size"] == s]
        if len(d):
            p(f"{f'{s} x {s}':10s}" + "".join(f"{d[f'IBFS_gap_{r}'].mean():>10.2f}" for r in IBFS_RULES)
              + f"{d.IBFS_time_VAM.mean():>10.2f}")
    for disp in DISPERSIONS:
        d = df[df.dispersion == disp].groupby("size")["IBFS_gap_VAM"].mean()
        p(f"  VAM gap range, {disp}: {d.min():.2f}-{d.max():.2f}%")
    p(f"  Check: largest gap between MODI (from VAM) and HiGHS optimum = "
      f"{df.MODI_check_gap.abs().max():.2e}%")
    return "\n".join(out)


def run_experiment(out_dir, S, reps, workers, timing_runs, sizes):
    specs = [(s, r, d, k, S, timing_runs)
             for s in sorted(sizes, reverse=True)  # big ones first: better load balance
             for r in RHOS for d in DISPERSIONS for k in range(reps)]
    print(f"Running {len(specs)} instances, {S} scenarios per scheme, {workers} worker(s)...")
    t0 = time.time()
    rows = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, row in enumerate(ex.map(run_instance, specs), 1):
                rows.append(row)
                print(f"  {i}/{len(specs)} done ({time.time() - t0:.0f} s)", flush=True)
    else:
        for i, spec in enumerate(specs, 1):
            rows.append(run_instance(spec))
            print(f"  {i}/{len(specs)} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows).sort_values(["size", "dispersion", "rho", "rep"]).reset_index(drop=True)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "instances.csv"), index=False)
    text = (f"Run settings: {len(df)} instances, S = {S} scenarios per scheme, "
            f"{reps} replications, timing runs = {timing_runs}, seed = {BASE_SEED}\n"
            f"Total wall time: {time.time() - t0:.0f} s\n\n" + summarise(df))
    with open(os.path.join(out_dir, "summary_tables.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["example", "experiment", "all"], nargs="?", default="all")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--scenarios", type=int, default=1000, help="S, scenarios per scheme (paper: 1000)")
    ap.add_argument("--reps", type=int, default=5, help="replications per setting (paper: 5)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--timing-runs", type=int, default=10, help="runs averaged for M7 (paper: 10; P5 uses 30%%)")
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = ap.parse_args(argv)
    if args.task in ("example", "all"):
        run_example(args.out, S=args.scenarios)
        print()
    if args.task in ("experiment", "all"):
        run_experiment(args.out, args.scenarios, args.reps, args.workers, args.timing_runs, args.sizes)


if __name__ == "__main__":
    main()
