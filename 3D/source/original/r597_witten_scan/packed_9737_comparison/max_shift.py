"""Paired maximum fractional change across the 3D mass grid on each frozen device."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scan import (OUT, SCAN, SMALL, LARGE, MASSES, PACKED, LAYOUT, FieldSolver,
                  graph, inherited_slots, project, readout, jackknife_stderr, sample_hash)


def field_grid(radius):
    if radius == SMALL:
        certificate = json.loads((OUT / 'devices.json').read_text())['small']['limits']['4.0']
    else:
        certificate = json.loads((SCAN / 'packed_radius_thresholds' / 'R5.97.json').read_text())
    end = certificate['positive_through_nT']
    previous = pd.read_csv(OUT / 'fixed_mass_field_scan.csv')
    fields = previous.loc[(previous.R == radius) & (previous.B_nT < end), 'B_nT']
    return np.unique(np.r_[fields, end])


def fit_field(task):
    radius, field, directory = task
    dest = directory / f'R{radius:.2f}_B{field:.5f}.npz'
    if dest.exists():
        return
    with threadpool_limits(1):
        c = graph(radius)
        layout = PACKED if radius == SMALL else LAYOUT
        a, _ = project(c, inherited_slots(layout, c['ids']))
        p = readout(c, radius)
        ref = pd.read_csv(SCAN / 'zero' / f'R{radius:.2f}.csv').set_index('mu').loc[MASSES]
        for key, group in [('source_sha256', 'source_ids'), ('target_sha256', 'ids')]:
            assert ref[key].eq(sample_hash(p[group])).all()
        solver = FieldSolver(c, a, p, field, radius, block_size=48, predictor_cache_mib=400)
        delta, replicates = [], []
        for mass in MASSES:
            row = solver.fit(mass, return_replicates=True)
            assert row['status'] == 'positive_fit' and row['min_G'] > 0
            delta.append(row['Delta'])
            replicates.append(row['source_replicates'])
        if field == 0:
            np.testing.assert_allclose(delta, ref.Delta, rtol=0, atol=2e-10)
        tmp = dest.with_suffix('.tmp.npz')
        np.savez(tmp, delta=delta, replicates=replicates, masses=MASSES)
        tmp.replace(dest)
        print(f'R={radius:.2f}, B={field:g} nT, {len(MASSES)} fits', flush=True)


def collect(tasks):
    envelopes, details = [], []
    for radius in (SMALL, LARGE):
        for r, field, directory in tasks:
            if r != radius:
                continue
            with np.load(directory / f'R{r:.2f}_B{field:.5f}.npz') as data:
                np.testing.assert_array_equal(data['masses'], MASSES)
                delta, replicates = data['delta'], data['replicates']
            assert replicates.shape == (len(MASSES), 1024)
            if field == 0:
                zero, zero_reps = delta, replicates
            shifts = (delta - zero) / zero
            paired = (replicates - zero_reps) / zero_reps
            i = np.argmax(np.abs(shifts))
            envelopes.append(dict(R=r, B_nT=field, max_abs_R_delta=abs(shifts[i]),
                                  maximizing_m2_over_J=MASSES[i] if field else np.nan,
                                  paired_source_jackknife_se=jackknife_stderr(np.max(abs(paired), axis=0)),
                                  n_masses=len(MASSES), n_sources=replicates.shape[1]))
            for j, mass in enumerate(MASSES):
                details.append(dict(R=r, B_nT=field, mu=mass, Delta=delta[j], Delta0=zero[j],
                                    R_delta=shifts[j], paired_source_jackknife_se=jackknife_stderr(paired[j])))
    details = pd.DataFrame(details)
    # Cross-check each previously evaluated mass/field against the archived plots.
    fixed = pd.read_csv(OUT / 'fixed_mass_field_scan.csv')
    map_grid = pd.read_csv(OUT / 'compact_delta_mass_field.csv')
    large_field = pd.read_csv(SCAN / 'field' / 'R5.97.csv')
    for archive in (fixed, map_grid, large_field):
        overlap = details.merge(archive, on=['R','B_nT','mu'], suffixes=('', '_old'), validate='one_to_one')
        assert len(overlap) > 0
        np.testing.assert_allclose(overlap.Delta, overlap.Delta_old, rtol=0, atol=2e-10)
        if 'R_delta_paired_se' in overlap:
            np.testing.assert_allclose(overlap.paired_source_jackknife_se, overlap.R_delta_paired_se,
                                       rtol=0, atol=2e-10)
    details.to_csv(OUT / 'fractional_shift_per_mass.csv', index=False)
    pd.DataFrame(envelopes).to_csv(OUT / 'max_fractional_shift.csv', index=False)


def run(directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    tasks = [(r, b, directory) for r in (LARGE, SMALL) for b in field_grid(r)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit_field, tasks, chunksize=1))
    collect(tasks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with TemporaryDirectory(prefix='3d_max_shift_') as directory:
        run(Path(directory), args.workers)
