"""Adaptive minimax refinement with targeted swaps and whole-wire reinsertions."""
from dataclasses import dataclass

import numpy as np

from wire_layout import njit, positions, signed_areas, _cost, _swaps


@dataclass
class AggressiveConfig:
    seed: int = 96173
    cycles: int = 8
    epochs: int = 120
    moves_per_epoch: int = 10000
    polish_moves: int = 200000
    insertion_trials: int = 2500

    def validate(self):
        values = (self.cycles, self.epochs, self.moves_per_epoch)
        if self.seed < 0 or min(values) < 1 or min(self.polish_moves, self.insertion_trials) < 0:
            raise ValueError('Invalid refinement budget.')
        if any(int(v) != v for v in (*values, self.polish_moves, self.insertion_trials, self.seed)):
            raise ValueError('Refinement budgets and seed must be integers.')
        return self


@njit(cache=True)
def _insert_position(p, source, target):
    if p == source:
        return target
    if source < target and source < p <= target:
        return p-1
    if target < source and target <= p < source:
        return p+1
    return p


@njit(cache=True)
def _insertions(rows, cols, pos, areas, faces, scale, trials, seed):
    """Move a wire to a new position while shifting intervening wires by one.

    Every face is evaluated for a proposal, including faces of shifted wires.
    Accepted moves improve (global maximum area, total smooth area cost).
    This supplies moves unavailable to a single pair swap without accepting an
    intermediate increase in the largest area.
    """
    np.random.seed(seed)
    trial_areas = np.empty_like(areas)
    accepted = 0
    current_max = areas.max()
    for _ in range(trials):
        isrow = np.random.random() < .5
        order = rows if isrow else cols
        n = len(order)
        if n < 2:
            continue
        if np.random.random() < .9:
            # Mix the true bottleneck with other large rectangles.
            face = int(np.argmax(areas)) if np.random.random() < .7 else np.random.randint(len(faces))
            off = 0 if isrow else 2
            side = np.random.randint(2)
            source = pos[faces[face, off+side]]
            other = pos[faces[face, off+1-side]]
            r = np.random.random()
            if r < .45:
                target = other + (1 if np.random.random() < .5 else -1)
            elif r < .75:
                width = max(2, abs(source-other)//6)
                target = (source+other)//2 + np.random.randint(-width, width+1)
            else:
                width = max(2, n//80)
                target = source+np.random.randint(-width, width+1)
            target = min(n-1, max(0, target))
        else:
            source, target = np.random.randint(n), np.random.randint(n)
        if source == target:
            continue
        new_max = 0
        delta = 0.
        for f in range(len(faces)):
            q = faces[f]
            r1, r2, c1, c2 = pos[q[0]], pos[q[1]], pos[q[2]], pos[q[3]]
            if isrow:
                r1 = _insert_position(r1, source, target)
                r2 = _insert_position(r2, source, target)
            else:
                c1 = _insert_position(c1, source, target)
                c2 = _insert_position(c2, source, target)
            area = abs((r2-r1)*(c2-c1))
            trial_areas[f] = area
            new_max = max(new_max, area)
            if area != areas[f]:
                delta += _cost(area, scale)-_cost(areas[f], scale)
            # A global-maximum increase is rejected regardless of later faces.
            if new_max > current_max:
                break
        if new_max > current_max or (new_max == current_max and delta >= 0):
            continue
        moved = order[source]
        if source < target:
            for k in range(source, target):
                order[k] = order[k+1]
                pos[order[k]] = k
        else:
            for k in range(source, target, -1):
                order[k] = order[k-1]
                pos[order[k]] = k
        order[target] = moved
        pos[moved] = target
        areas[:] = trial_areas
        current_max = new_max
        accepted += 1
    return accepted


def refine_layout(cx, cfg=None, warm_start=None, extra_seeds=(), verbose=True):
    cfg = (cfg or AggressiveConfig()).validate()
    if warm_start is None and not extra_seeds:
        raise ValueError('Refinement requires at least one existing layout.')
    seeds = ([] if warm_start is None else [warm_start])+list(extra_seeds)
    for rows, cols in seeds:
        if not (np.array_equal(np.sort(rows), cx['rows0'])
                and np.array_equal(np.sort(cols), cx['cols0'])):
            raise ValueError('Seed is not a permutation of these bipartitions.')
    rng = np.random.default_rng(cfg.seed)
    reference_scale = float(min(np.abs(signed_areas(cx, *s)).max() for s in seeds))

    def key(rows, cols):
        ar = np.abs(signed_areas(cx, rows, cols))
        z = ar/reference_scale
        return int(ar.max()), float(np.sum(z*z+8*z**8))

    seeds.sort(key=lambda s: key(*s))
    best_rows, best_cols = (s.copy() for s in seeds[0])
    best_key = key(best_rows, best_cols)
    initial_max = best_key[0]
    history = []

    def retain(rows, cols):
        nonlocal best_rows, best_cols, best_key
        candidate = key(rows, cols)
        if candidate < best_key:
            best_rows, best_cols, best_key = rows.copy(), cols.copy(), candidate

    def verify(rows, cols, pos, areas):
        if not (np.array_equal(pos, positions(cx, rows, cols))
                and np.array_equal(areas, np.abs(signed_areas(cx, rows, cols)))):
            raise AssertionError('Refinement position/face-area bookkeeping failed.')

    for cycle in range(cfg.cycles):
        before = best_key[0]
        # Recalibrate the cost each cycle so large-face penalties remain strong.
        scale = float(best_key[0])
        rows, cols = best_rows.copy(), best_cols.copy()
        if cycle > 0 and cycle % 3 == 2:
            # Short block moves diversify the starting basin without destroying
            # every good neighborhood at once. Incumbents remain saved separately.
            for _ in range(max(5, cx['n']//1000)):
                order = rows if rng.random() < .5 else cols
                i = int(rng.integers(len(order)))
                j = int(np.clip(i+rng.integers(-max(3, len(order)//200),
                                                max(3, len(order)//200)+1), 0, len(order)-1))
                v = order[i]
                if i < j:
                    order[i:j] = order[i+1:j+1]
                elif j < i:
                    order[j+1:i+1] = order[j:i]
                order[j] = v
        pos = positions(cx, rows, cols)
        areas = np.abs(signed_areas(cx, rows, cols))
        for epoch in range(cfg.epochs):
            fraction = epoch/max(1, cfg.epochs-1)
            # Cooler than the initial coarse search; focus narrows to the actual
            # bottlenecks while still allowing occasional uphill exploration.
            start_temp = .015 if cycle % 2 == 0 else .003
            temperature = start_temp*(1e-7/start_temp)**fraction
            nworst = min(len(areas), max(4, int(240*(1-fraction)**2)))
            worst = np.argpartition(areas, len(areas)-nworst)[-nworst:].astype(np.int64)
            accepted, br, bc = _swaps(rows, cols, pos, areas, cx['F'], cx['vf_ptr'],
                                      cx['vf_ids'], worst, scale, temperature,
                                      cfg.moves_per_epoch, int(rng.integers(2**31-1)), False)
            retain(br, bc)
            verify(rows, cols, pos, areas)
            history.append(dict(cycle=cycle, stage='anneal', epoch=epoch,
                                max_area=int(areas.max()), best_max_area=best_key[0],
                                scale=scale, acceptance=accepted/cfg.moves_per_epoch))
        rows, cols = best_rows.copy(), best_cols.copy()
        pos = positions(cx, rows, cols)
        areas = np.abs(signed_areas(cx, rows, cols))
        inserted = _insertions(rows, cols, pos, areas, cx['F'], float(best_key[0]),
                               cfg.insertion_trials, int(rng.integers(2**31-1)))
        verify(rows, cols, pos, areas)
        retain(rows, cols)
        history.append(dict(cycle=cycle, stage='insertion', accepted=inserted,
                            best_max_area=best_key[0]))
        for start in range(0, cfg.polish_moves, 10000):
            moves = min(10000, cfg.polish_moves-start)
            stage = int(4*start/max(1, cfg.polish_moves))
            nworst = min(len(areas), (200, 50, 10, 1)[stage])
            worst = np.argpartition(areas, len(areas)-nworst)[-nworst:].astype(np.int64)
            accepted, br, bc = _swaps(rows, cols, pos, areas, cx['F'], cx['vf_ptr'],
                                      cx['vf_ids'], worst, float(best_key[0]), 0., moves,
                                      int(rng.integers(2**31-1)), True)
            retain(br, bc)
            verify(rows, cols, pos, areas)
        if best_key[0] > before:
            raise AssertionError('A refinement cycle lost the incumbent.')
        if verbose:
            print(f'  adaptive cycle {cycle+1}/{cfg.cycles}: {before:,} -> '
                  f'{best_key[0]:,} grid^2; {inserted} wire insertions', flush=True)
    ar = np.abs(signed_areas(cx, best_rows, best_cols))
    return dict(rows=best_rows, cols=best_cols, history=history,
                report=dict(method='adaptive multi-cycle annealing, global-minimax polish, wire insertion; heuristic',
                            original_max_area_grid=int(np.abs(signed_areas(cx, cx['rows0'], cx['cols0'])).max()),
                            initial_max_area_grid=initial_max, best_max_area_grid=int(ar.max()),
                            p99_area_grid=float(np.quantile(ar, .99)), mean_area_grid=float(ar.mean()),
                            energy_tie_breaker=best_key[1], area_scale_grid=reference_scale,
                            globally_optimal=False))
