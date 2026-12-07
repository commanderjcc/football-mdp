"""Exact, vectorized solutions of many small zero-sum matrix games.

The row player maximizes and the column player minimizes. Each game is solved
by the Shapley–Snow characterization. Every matrix game has an extreme optimal
strategy pair given by a nonsingular square submatrix ``M``:

    p = 1ᵀ adj(M) / (1ᵀ adj(M) 1),  q = adj(M) 1 / (1ᵀ adj(M) 1),  v = det(M) / (1ᵀ adj(M) 1).

Candidate submatrices are tried in a fixed order: pure saddles first, then
2×2, 3×3 and 4×4. A candidate is accepted when both strategies are
nonnegative and neither player can gain by deviating. A caller can pass a
hint, the candidate accepted for a similar game, which is checked first.
Backward induction uses the previous clock second's support. Payoffs are
shifted to be strictly positive so that ``det(M)`` is nonzero at every
accepted kernel. Any game left unsolved, which should only happen through
numerical degeneracy, falls back to a linear program.
"""

from __future__ import annotations

from functools import cache
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

TOLERANCE = 1e-9


@cache
def candidates(m: int, n: int) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Square submatrices in solving order; a pure saddle (r, c) has index ``r * n + c``."""
    return tuple((rows, cols) for k in range(1, min(m, n) + 1)
                 for rows in combinations(range(m), k) for cols in combinations(range(n), k))


def _lp(a: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    m, n = a.shape
    res = linprog(np.r_[np.zeros(m), -1.0], A_ub=np.c_[-a.T, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=[np.r_[np.ones(m), 0.0]], b_eq=[1.0], bounds=[(0.0, None)] * m + [(None, None)],
                  method="highs-ds")
    if not res.success:
        raise RuntimeError(f"Matrix-game LP failed: {res.message}")
    p = np.maximum(res.x[:-1], 0.0)
    q = np.maximum(-res.ineqlin.marginals, 0.0)
    return float(res.x[-1]), p / p.sum(), q / q.sum()


def _check(b: np.ndarray, rows: tuple[int, ...], cols: tuple[int, ...], tol: np.ndarray):
    """Shapley–Snow candidate for the games ``b`` (shifted positive): validity mask, value, p, q."""
    count, m, n = b.shape
    k = len(rows)
    sub = b[:, rows][:, :, cols]
    if k == 1:
        det = sub[:, 0, 0]
        adj = np.ones((count, 1, 1))
    else:
        det = np.linalg.det(sub)
        ok = np.abs(det) > 1e-12
        adj = np.zeros_like(sub)
        if ok.any():
            adj[ok] = np.linalg.inv(sub[ok]) * det[ok, None, None]
        det = np.where(ok, det, np.nan)
    denom = adj.sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        p_sub = adj.sum(axis=1) / denom[:, None]
        q_sub = adj.sum(axis=2) / denom[:, None]
        v = det / denom
    p = np.zeros((count, m))
    q = np.zeros((count, n))
    p[:, rows] = p_sub
    q[:, cols] = q_sub
    valid = (np.isfinite(v) & (p >= -tol[:, None]).all(1) & (q >= -tol[:, None]).all(1)
             & (np.einsum("im,imn->in", p, b) >= v[:, None] - tol[:, None]).all(1)
             & (np.einsum("imn,in->im", b, q) <= v[:, None] + tol[:, None]).all(1))
    return valid, v, p, q


def solve_games(payoff: np.ndarray, tolerance: float = TOLERANCE, hint: np.ndarray | None = None):
    """Solve ``(N, m, n)`` games: values ``(N,)``, row ``(N, m)`` and column ``(N, n)`` strategies,
    and the accepted candidate index ``(N,)`` (-1 for the LP fallback)."""
    a = np.asarray(payoff, dtype=float)
    if a.ndim != 3 or min(a.shape[1:]) < 1:
        raise ValueError("payoff must have shape (N, m, n)")
    count, m, n = a.shape
    value = np.full(count, np.nan)
    row = np.zeros((count, m))
    col = np.zeros((count, n))
    chosen = np.full(count, -1)
    if count == 0:
        return value, row, col, chosen
    shift = 1.0 - a.min(axis=(1, 2))
    b = a + shift[:, None, None]
    tol = tolerance * np.maximum(1.0, b.max(axis=(1, 2)))
    cands = candidates(m, n)

    def accept(idx: np.ndarray, which: int, valid, v, p, q) -> None:
        hit = idx[valid]
        value[hit] = v[valid] - shift[hit]
        pv, qv = np.maximum(p[valid], 0.0), np.maximum(q[valid], 0.0)
        row[hit] = pv / pv.sum(1, keepdims=True)
        col[hit] = qv / qv.sum(1, keepdims=True)
        chosen[hit] = which

    # Pure saddles, in row-major order.
    saddle = ((b >= b.max(axis=1, keepdims=True) - tol[:, None, None])
              & (b <= b.min(axis=2, keepdims=True) + tol[:, None, None])).reshape(count, m * n)
    has = saddle.any(axis=1)
    first = np.argmax(saddle, axis=1)
    idx = np.flatnonzero(has)
    if idx.size:
        r, c = np.divmod(first[idx], n)
        p, q = np.eye(m)[r], np.eye(n)[c]
        accept(idx, -2, np.ones(idx.size, bool), b[idx, r, c], p, q)
        chosen[idx] = first[idx]
    todo = np.flatnonzero(~has)
    if hint is not None and todo.size:
        hint = np.asarray(hint)[todo]
        for h in np.unique(hint[hint >= m * n]):
            idx = todo[hint == h]
            accept(idx, int(h), *_check(b[idx], *cands[h], tol[idx]))
        todo = todo[np.isnan(value[todo])]
    for which in range(m * n, len(cands)):
        if todo.size == 0:
            break
        accept(todo, which, *_check(b[todo], *cands[which], tol[todo]))
        todo = todo[np.isnan(value[todo])]
    for i in todo:
        value[i], row[i], col[i] = _lp(a[i])
    return value, row, col, chosen


def solve_game(payoff: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    value, row, col, _ = solve_games(np.asarray(payoff, dtype=float)[None])
    return float(value[0]), row[0], col[0]
