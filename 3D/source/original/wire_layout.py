"""Field-independent minimax heuristics for a bipartite crossed-wire layout.

No global optimality certificate is claimed. Every incumbent is ranked by the
exact maximum plaquette area, followed by a smooth area cost as a tie breaker.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
from scipy.constants import h, e
from scipy.sparse.csgraph import reverse_cuthill_mckee

# Project-local installation is optional; ordinary pip installations also work.
_local = Path(__file__).resolve().parent / '.python-deps'
if _local.is_dir():
    sys.path.insert(0, str(_local))
from numba import njit

from honeycomb import require_zero

PHI0 = h / (2 * e)  # superconducting flux quantum, Wb


@dataclass
class OptimizationConfig:
    seed: int = 1729
    restarts: int = 4
    epochs: int = 80
    moves_per_epoch: int = 5000
    polish_moves: int = 60000

    def validate(self):
        if self.seed < 0 or min(self.restarts, self.epochs, self.moves_per_epoch) < 1:
            raise ValueError('Use a nonnegative seed and positive optimization budgets.')
        if self.polish_moves < 0:
            raise ValueError('polish_moves must be nonnegative.')


def positions(cx, rows, cols):
    p = np.empty(cx['n'], dtype=np.int64)
    p[rows] = np.arange(len(rows))
    p[cols] = np.arange(len(cols))
    return p


def signed_areas(cx, rows, cols):
    p = positions(cx, rows, cols)
    f = cx['F']
    return (p[f[:, 1]] - p[f[:, 0]]) * (p[f[:, 3]] - p[f[:, 2]])


def audit_layout(cx, rows, cols, spacing_m=1e-6):
    """Independently check permutation, rectangles, Stokes, and cube closure.

    All circulations are real and unwrapped. No angle(), modulo, or phase
    reduction enters either the objective or the reported flux.
    """
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError('spacing_m must be positive and finite.')
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    if not np.array_equal(np.sort(rows), cx['rows0']):
        raise AssertionError('Invalid row permutation.')
    if not np.array_equal(np.sort(cols), cx['cols0']):
        raise AssertionError('Invalid column permutation.')
    p = positions(cx, rows, cols)
    f = cx['F']
    signed = signed_areas(cx, rows, cols)
    bi = cx['A'][rows][:, cols].tocsr()
    full = sp.bmat([[None, bi], [bi.T, None]], format='csr')
    order = np.r_[rows, cols]
    require_zero(full - cx['A'][order][:, order], 'Exact graph preservation')
    for ui, vi in ((0, 2), (0, 3), (1, 2), (1, 3)):
        if not np.all(np.asarray(bi[p[f[:, ui]], p[f[:, vi]]]).ravel() == 1):
            raise AssertionError('A plaquette lost one of its four junctions.')
    xp = p[f[:, [2, 3, 3, 2]]]
    yp = p[f[:, [0, 0, 1, 1]]]
    shoelace = np.sum(xp * np.roll(yp, -1, axis=1)
                       - yp * np.roll(xp, -1, axis=1), axis=1)
    if not np.array_equal(shoelace, 2 * signed):
        raise AssertionError('Rectangle area disagrees with shoelace area.')
    # Integer, uncentered gauge makes this Stokes check EXACT (grid units).
    edge_connection = p[cx['edge_u']] * p[cx['edge_v']]
    require_zero(sp.csr_matrix((cx['C'] @ edge_connection - signed)[:, None]),
                 'Integer unwrapped Stokes identity')
    if np.any(cx['S3'] @ signed):
        raise AssertionError('Unwrapped signed areas do not close on a cube.')
    factor = 2 * np.pi * 1e-9 * spacing_m ** 2 / PHI0
    return dict(
        rows=rows, cols=cols, B=bi, signed_area_grid=signed,
        theta_per_nT=factor * signed,
        report=dict(graph_preserved=True, all_four_junctions=True,
                    integer_stokes_exact=True, integer_cube_closure_exact=True,
                    max_area_grid=int(np.abs(signed).max()),
                    max_area_m2=float(np.abs(signed).max() * spacing_m ** 2)))


@njit(cache=True)
def _cost(area, scale):
    x = area / scale
    x2 = x * x
    x4 = x2 * x2
    return x2 + 8 * x4 * x4


@njit(cache=True)
def _update_tree(tree, leaf_base, face, area):
    k = leaf_base + face
    tree[k] = area
    k //= 2
    while k:
        tree[k] = max(tree[2*k], tree[2*k+1])
        k //= 2


@njit(cache=True)
def _swaps(rows, cols, pos, areas, faces, ptr, ids, worst, scale, temp,
           moves, seed, greedy):
    """Incremental affected-face updates with an exact global-maximum tree.

    Save the best permutation after EACH accepted move, including improvements
    that disappear before the end of an annealing epoch.
    """
    np.random.seed(seed)
    nf = len(faces)
    base = 1
    while base < nf:
        base *= 2
    tree = np.zeros(2*base, dtype=np.int64)
    tree[base:base+nf] = areas
    for k in range(base-1, 0, -1):
        tree[k] = max(tree[2*k], tree[2*k+1])
    energy = 0.0
    for area in areas:
        energy += _cost(area, scale)
    best_max, best_energy = tree[1], energy
    best_rows, best_cols = rows.copy(), cols.copy()
    seen = np.zeros(nf, dtype=np.int64)
    # A {4,3,5} vertex belongs to at most 30 square faces.
    affected = np.empty(60, dtype=np.int64)
    trial = np.empty(60, dtype=np.int64)
    accepted = 0
    for move in range(moves):
        isrow = np.random.random() < .5
        order = rows if isrow else cols
        n = len(order)
        if n < 2:
            continue
        if len(worst) and np.random.random() < .9:
            f = worst[np.random.randint(len(worst))]
            off = 0 if isrow else 2
            side = np.random.randint(2)
            i = pos[faces[f, off + side]]
            other = pos[faces[f, off + 1-side]]
            r = np.random.random()
            if r < .60:
                width = max(2, abs(i-other)//4)
                j = (i+other)//2 + np.random.randint(-width, width+1)
                j = max(0, min(n-1, j))
            elif r < .85:
                width = max(2, n//50)
                j = max(0, min(n-1, i+np.random.randint(-width, width+1)))
            else:
                j = np.random.randint(n)
        else:
            i, j = np.random.randint(n), np.random.randint(n)
        if i == j:
            continue
        u, v = order[i], order[j]
        count = 0
        for vertex in (u, v):
            for t in range(ptr[vertex], ptr[vertex+1]):
                f = ids[t]
                if seen[f] != move+1:
                    seen[f] = move+1
                    affected[count] = f
                    count += 1
        if count == 0:
            continue
        pos[u], pos[v] = j, i
        delta = 0.0
        old_global_max = tree[1]
        for k in range(count):
            f = affected[k]
            q = faces[f]
            new = abs((pos[q[1]]-pos[q[0]])*(pos[q[3]]-pos[q[2]]))
            trial[k] = new
            delta += _cost(new, scale) - _cost(areas[f], scale)
        if greedy:
            for k in range(count):
                _update_tree(tree, base, affected[k], trial[k])
            accept = tree[1] < old_global_max or (tree[1] == old_global_max and delta < 0)
        else:
            d = delta / count
            accept = d <= 0 or (temp > 0 and np.random.random() < np.exp(-d/temp))
        if accept:
            order[i], order[j] = v, u
            for k in range(count):
                f = affected[k]
                areas[f] = trial[k]
                if not greedy:
                    _update_tree(tree, base, f, trial[k])
            energy += delta
            accepted += 1
            if tree[1] < best_max or (tree[1] == best_max and energy < best_energy):
                best_max, best_energy = tree[1], energy
                best_rows[:] = rows
                best_cols[:] = cols
        else:
            pos[u], pos[v] = i, j
            if greedy:
                for k in range(count):
                    f = affected[k]
                    _update_tree(tree, base, f, areas[f])
    return accepted, best_rows, best_cols


def optimize_layout(cx, cfg=None, warm_start=None, verbose=True):
    """Multi-start area search; independent of magnetic field and wire spacing."""
    cfg = cfg or OptimizationConfig()
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)
    rcm = reverse_cuthill_mckee(cx['A'], symmetric_mode=True)
    rr = rcm[cx['parity'][rcm] == 0].astype(np.int64)
    cc = rcm[cx['parity'][rcm] == 1].astype(np.int64)
    seeds = [(cx['rows0'].copy(), cx['cols0'].copy()), (rr.copy(), cc.copy())]
    # Keep all intermediate median layouts, since later sweeps can worsen minimax.
    for _ in range(30):
        p = positions(cx, rr, cc)
        rr = rr[np.argsort([np.median(p[cx['nbrs'][v]]) for v in rr], kind='stable')]
        p = positions(cx, rr, cc)
        cc = cc[np.argsort([np.median(p[cx['nbrs'][v]]) for v in cc], kind='stable')]
        seeds.append((rr.copy(), cc.copy()))
    if warm_start is not None:
        wr, wc = warm_start
        if not (np.array_equal(np.sort(wr), cx['rows0'])
                and np.array_equal(np.sort(wc), cx['cols0'])):
            raise ValueError('Invalid warm-start bipartitions.')
        seeds.append((wr.copy(), wc.copy()))
    scale = float(min(np.abs(signed_areas(cx, r, c)).max() for r, c in seeds))

    def key(r, c):
        a = np.abs(signed_areas(cx, r, c))
        return (int(a.max()), float(np.sum((a/scale)**2 + 8*(a/scale)**8)))

    seeds.sort(key=lambda rc: key(*rc))
    best_rows, best_cols = (v.copy() for v in seeds[0])
    best_key = key(best_rows, best_cols)
    initial_max = best_key[0]
    original_max = int(np.abs(signed_areas(cx, cx['rows0'], cx['cols0'])).max())
    history = []

    def retain(r, c):
        nonlocal best_rows, best_cols, best_key
        k = key(r, c)
        if k < best_key:
            best_rows, best_cols, best_key = r.copy(), c.copy(), k

    for restart in range(cfg.restarts):
        # Distinct seed layouts supplement perturbations of the incumbent.
        if restart == 0 or restart % 2 == 0:
            rows, cols = best_rows.copy(), best_cols.copy()
        else:
            rows, cols = (v.copy() for v in seeds[min(restart, len(seeds)-1)])
        if restart > 0 and restart % 2 == 0:
            for _ in range(max(20, cx['n']//120)):
                order = rows if rng.random() < .5 else cols
                i, j = rng.integers(len(order), size=2)
                order[i], order[j] = order[j], order[i]
        p = positions(cx, rows, cols)
        ar = np.abs(signed_areas(cx, rows, cols))
        for epoch in range(cfg.epochs):
            t = .10 * (1e-5/.10)**(epoch/max(1, cfg.epochs-1))
            nw = min(200, len(ar))
            worst = np.argpartition(ar, len(ar)-nw)[-nw:].astype(np.int64)
            acc, br, bc = _swaps(rows, cols, p, ar, cx['F'], cx['vf_ptr'],
                                cx['vf_ids'], worst, scale, t, cfg.moves_per_epoch,
                                int(rng.integers(2**31-1)), False)
            retain(br, bc)
            if not (np.array_equal(p, positions(cx, rows, cols)) and
                    np.array_equal(ar, np.abs(signed_areas(cx, rows, cols)))):
                raise AssertionError('Incremental annealing bookkeeping drift.')
            history.append(dict(restart=restart, stage='anneal', epoch=epoch,
                                best_max_area_grid=best_key[0],
                                current_max_area_grid=int(ar.max()),
                                acceptance=acc/cfg.moves_per_epoch))
        rows, cols = best_rows.copy(), best_cols.copy()
        p = positions(cx, rows, cols)
        ar = np.abs(signed_areas(cx, rows, cols))
        for start in range(0, cfg.polish_moves, 5000):
            moves = min(5000, cfg.polish_moves-start)
            nw = min(250, len(ar))
            worst = np.argpartition(ar, len(ar)-nw)[-nw:].astype(np.int64)
            acc, br, bc = _swaps(rows, cols, p, ar, cx['F'], cx['vf_ptr'],
                                cx['vf_ids'], worst, scale, 0., moves,
                                int(rng.integers(2**31-1)), True)
            retain(br, bc)
            if not (np.array_equal(p, positions(cx, rows, cols)) and
                    np.array_equal(ar, np.abs(signed_areas(cx, rows, cols)))):
                raise AssertionError('Incremental polishing bookkeeping drift.')
            history.append(dict(restart=restart, stage='polish', epoch=start//5000,
                                best_max_area_grid=best_key[0],
                                current_max_area_grid=int(ar.max()), acceptance=acc/moves))
        if verbose:
            print(f'  restart {restart+1}/{cfg.restarts}: best max area '
                  f'{best_key[0]:,} grid^2 (initial {initial_max:,})', flush=True)
    area = np.abs(signed_areas(cx, best_rows, best_cols))
    return dict(rows=best_rows, cols=best_cols, history=history,
                report=dict(method='multi-start heuristic; no optimality certificate',
                            original_max_area_grid=original_max,
                            initial_max_area_grid=initial_max,
                            best_max_area_grid=int(area.max()),
                            p99_area_grid=float(np.quantile(area, .99)),
                            mean_area_grid=float(area.mean()),
                            energy_tie_breaker=best_key[1], area_scale_grid=scale))
