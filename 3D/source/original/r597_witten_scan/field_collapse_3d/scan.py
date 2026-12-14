"""Fixed-reference boundary fits on four compact balls of the frozen R=5.97 layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
SCAN = OUT.parent
sys.path.insert(0, str(SCAN / 'packed_radius_comparison'))
from compare import FieldSolver, LAYOUT, graph, inherited_slots, jackknife_stderr, project, readout, sample_hash

RADII = (5.10, 5.35, 5.65, 5.97)
MASSES = np.arange(33) / 8
COMMON_FIELDS = [0., .05, .1, .2, .3, .45, .6, .8, 1., 1.5, 2., 3., 4., 5., 6., 7.5, 9.]


def certificate(radius):
    return json.loads((SCAN/'packed_radius_thresholds'/f'R{radius:.2f}.json').read_text())


def fields(radius):
    end = certificate(radius)['positive_through_nT']
    return [b for b in COMMON_FIELDS if b < end] + [end]


def layout(radius):
    c = graph(radius)
    old = inherited_slots(LAYOUT, c['ids'])
    slots = np.empty_like(old)
    for family in (0, 1):
        wires = c['parity'] == family
        occupied, slots[wires] = np.unique(old[wires], return_inverse=True)
        assert len(occupied) == wires.sum()
    return c, slots


def checkpoint(radius, field):
    return OUT/'fits'/f'R{radius:.2f}_B{field:.5f}.npz'


def fit_field(task):
    r, b = task
    path = checkpoint(r, b)
    if path.exists():
        return
    with threadpool_limits(1):
        c, slots = layout(r)
        a, _ = project(c, slots)
        p = readout(c, r)
        ref = pd.read_csv(SCAN/'zero'/f'R{r:.2f}.csv').set_index('mu').loc[MASSES]
        source_hash, target_hash = sample_hash(p['source_ids']), sample_hash(p['ids'])
        assert ref.source_sha256.eq(source_hash).all() and ref.target_sha256.eq(target_hash).all()
        np.testing.assert_array_equal(np.sort(p['ids']), np.flatnonzero(c['rho'] >= certificate(r)['rho_cut']))
        solver = FieldSolver(c, a, p, b, r, block_size=48, predictor_cache_mib=400)
        delta, reps, least = [], [], []
        for mu in MASSES:
            row = solver.fit(mu, return_replicates=True)
            assert row['status'] == 'positive_fit' and row['min_G'] > 0
            assert row['n_pairs'] == 1024*(len(p['ids'])-1) and row['negative_pairs'] == row['zero_pairs'] == 0
            delta.append(row['Delta'])
            reps.append(row['source_replicates'])
            least.append(row['min_G'])
        if b == 0:
            np.testing.assert_allclose(delta, ref.Delta, atol=2e-10, rtol=0)
            np.testing.assert_allclose(jackknife_stderr(reps), ref.Delta_jackknife_stderr, atol=2e-10, rtol=0)
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, mu=MASSES, Delta=delta, replicates=reps, min_G=least,
                            source_hash=source_hash, target_hash=target_hash, slots_hash=sample_hash(slots))
        tmp.replace(path)
        print(f'R={r:.2f}, B={b:g} nT complete', flush=True)


def collect():
    rows, summary = [], []
    for r in RADII:
        c = certificate(r)
        n, bd = c['vertices'], c['boundary_sites']
        for b in fields(r):
            with np.load(checkpoint(r, b)) as fit:
                np.testing.assert_array_equal(fit['mu'], MASSES)
                delta, reps, least = fit['Delta'], fit['replicates'], fit['min_G']
                ids = tuple(fit[k].item() for k in ('source_hash', 'target_hash', 'slots_hash'))
            if b == 0:
                zero, zero_reps, zero_ids = delta, reps, ids
            assert ids == zero_ids and reps.shape == (len(MASSES), 1024)
            shift = (delta-zero)/zero
            paired = (reps-zero_reps)/zero_reps
            se, shift_se = jackknife_stderr(reps), jackknife_stderr(paired)
            max_i = np.argmax(abs(shift))
            summary.append(dict(N=n, R=r, B_nT=b, Y=abs(shift[max_i]),
                                Y_se=jackknife_stderr(np.max(abs(paired), axis=0)),
                                maximizing_m2_over_J=MASSES[max_i] if b else np.nan,
                                n_tied_maximizers=int(np.sum(abs(shift)==abs(shift[max_i])))))
            for j, mu in enumerate(MASSES):
                rows.append(dict(N=n, R=r, boundary_vertices=bd, B_nT=b, m2_over_J=mu,
                                 Delta=delta[j], Delta_se=se[j], Delta0=zero[j], R_delta=shift[j],
                                 R_delta_se=shift_se[j], min_sampled_G=least[j], sources=1024,
                                 ordered_pairs=1024*(bd-1)))
    data, envelope = pd.DataFrame(rows), pd.DataFrame(summary)
    old = pd.read_csv(SCAN/'packed_9737_comparison'/'fractional_shift_per_mass.csv')
    common = data.merge(old.rename(columns={'mu':'m2_over_J'}), on=['R','B_nT','m2_over_J'],
                        validate='one_to_one', suffixes=('','_previous'))
    assert set(common.R) == {5.1,5.97}
    for new, archived in [('Delta','Delta_previous'),('R_delta','R_delta_previous'),
                          ('R_delta_se','paired_source_jackknife_se')]:
        np.testing.assert_allclose(common[new], common[archived], atol=2e-10, rtol=0)
    data.to_csv(OUT/'per_mass.csv', index=False)
    envelope.to_csv(OUT/'field_summary.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    (OUT/'fits').mkdir(exist_ok=True)
    tasks = [(r,b) for r in reversed(RADII) for b in fields(r)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fit_field, tasks))
    collect()
