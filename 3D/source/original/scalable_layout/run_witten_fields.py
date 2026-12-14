"""Measure both fields on the fixed array and assemble the radius comparison."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from verify import evaluate_geometry, fit, layer, _shell_probes
from strict_loop_radius_scan import digest

HERE = Path(__file__).resolve().parent
OUT = HERE / 'witten_fields_R5p00_to_R5p50'
LAYOUT = HERE / 'fixed_R5p50' / 'wire_layout.npz'
CHECKSUM = 'db75aac85be60e525af05fcc050191487df3c69df6a7aec11abe07a2a5715624'
RADII = [n / 100 for n in range(500, 551, 5)]
MASSES = [n / 8 for n in range(33)]


def read_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def publish(path, rows):
    temp = path.with_suffix('.partial')
    fit.write_table(temp, rows)
    temp.replace(path)


def archived(radius, field):
    if field == 1:
        return HERE / 'fixed_R5p50' / f'fits_R{radius:.3f}_B1.csv'
    if radius == 5.0:
        return HERE.parent / 'witten_R5_field_comparison' / 'R_5.0000' / 'results.csv'
    return HERE / 'zero_field' / f'fits_R{radius:.3f}_B0.csv'


def measure(radius):
    with threadpool_limits(limits=1), np.load(LAYOUT) as layout:
        master, slots = layout['master_ids'], layout['slots']
        assert digest(master, layout['parity'], slots) == CHECKSUM
        cx, ids, phases, metrics = evaluate_geometry(radius, master, slots)
        probes, stats = _shell_probes(cx)
        assert np.array_equal(cx['X'], layout['X'][np.searchsorted(master, ids)])
        shell = dict(R=radius, n_vertices=len(ids), n_targets=len(probes['ids']),
                     n_sources=len(probes['source_ids']), rho_cut=stats['rho_outer'],
                     boundary_fraction=stats['boundary_fraction'],
                     boundary_shell_width=radius - stats['rho_outer'],
                     max_abs_phase_per_nT=metrics['max_abs_phase_per_nT'])
        cache_dir = OUT/'radius_data'
        cache_dir.mkdir(exist_ok=True, parents=True)
        publish(cache_dir/f'shell_{radius:.2f}.csv', [shell])
        blocks = None
        for field in (0, 1):
            save = cache_dir/f'R{radius:.2f}_B{field}.csv'
            base = read_table(archived(radius,field))
            existing = {float(row['mu']): row for row in base}
            if save.exists():
                existing.update({float(row['mu']):row for row in read_table(save)})
            missing = [mu for mu in MASSES if mu not in existing]
            if missing:
                if blocks is None:
                    blocks = fit.predictors(cx, probes)
                kernel = fit.m.weighted_kernel(cx, np.cos(field*phases), fit.m.pin_weights(cx,0))
                lam, error, _ = fit.m.smallest_eigenpair(kernel)
                if error > 1.e-7:
                    raise ArithmeticError('Minimum eigenvalue failed its residual check')
                for mu in missing:
                    row, _ = fit.mass_fit(cx, phases, probes, blocks, field, mu, lam)
                    existing[mu] = row
            rows = []
            for mu in MASSES:
                row = existing[mu]
                assert (float(row['R']), float(row['B_nT'])) == (radius, field)
                assert row['model'] == 'fixed_reference_gaussian' and row['status'] == 'positive_fit'
                assert int(row['negative_pairs']) == int(row['zero_pairs']) == 0 and float(row['min_G']) > 0
                assert int(row['n_pairs']) == (shell['n_targets']-1) * shell['n_sources']
                assert str(row['small_phase_checks_passed']) == 'True'
                if 'rho_cut' in row:
                    assert abs(float(row['rho_cut'])-shell['rho_cut'])<1.e-9
                row.update({k:shell[k] for k in ('n_sources','n_targets','boundary_fraction','rho_cut')})
                rows.append(row)
            publish(save,rows)
            print(f'R={radius:.2f} B={field} nT: {len(rows)} fits, {len(missing)} new', flush=True)
        layer.cache_clear()


def assemble():
    data = []
    shells = []
    for radius in RADII:
        shells.extend(read_table(OUT/'radius_data'/f'shell_{radius:.2f}.csv'))
        for field in (0, 1):
            rows = read_table(OUT/'radius_data'/f'R{radius:.2f}_B{field}.csv')
            assert [float(r['mu']) for r in rows] == MASSES
            assert all((float(r['R']),float(r['B_nT']))==(radius,field) for r in rows)
            data.extend(rows)
    assert len(data) == 726 and len(shells) == 11
    publish(OUT/'results.csv',data)
    publish(OUT/'shells.csv',shells)
    by_case = {(float(r['R']),float(r['B_nT']),float(r['mu'])):r for r in data}
    comparison = []
    h2 = 1 / np.sqrt(5.)
    b = 1 + 2*h2/5
    for shell in shells:
        radius = float(shell['R'])
        for mu in MASSES:
            zero, one = (by_case[radius,field,mu] for field in (0,1))
            target = mu / (8*h2)
            x = 2*target / (b + np.sqrt(b*b + 4*(h2/5)*target))
            witten = 1 + np.sqrt(1+x)
            np.testing.assert_allclose([float(zero['Delta_Witten']),float(one['Delta_Witten'])],
                                       witten, rtol=0, atol=2.e-14)
            d0, d1 = float(zero['Delta']), float(one['Delta'])
            se0, se1 = float(zero['Delta_jackknife_stderr']),float(one['Delta_jackknife_stderr'])
            assert np.isfinite([d0,d1,se0,se1]).all() and min(se0,se1) > 0
            comparison.append(dict(R=radius, mu=mu, n_vertices=int(shell['n_vertices']),
                                   n_boundary=int(shell['n_targets']), rho_cut=float(shell['rho_cut']),
                                   boundary_percent=100*float(shell['boundary_fraction']),
                                   Delta_Witten=zero['Delta_Witten'], Delta_0nT=d0, source_jackknife_se_0nT=se0,
                                   Delta_1nT=d1, source_jackknife_se_1nT=se1,
                                   Delta_0nT_minus_Witten=d0-witten, Delta_1nT_minus_Witten=d1-witten,
                                   Delta_1nT_minus_0nT=d1-d0))
    publish(OUT/'comparison.csv',comparison)
    methods = dict(layout_file='scalable_layout/fixed_R5p50/wire_layout.npz',
                   layout_sha256_vertex_parity_slot=CHECKSUM, physical_pitch_um=1,
                   radii=RADII, masses_squared_over_J=MASSES, fields_nT=[0,1],
                   target_boundary_fraction=.873, n_sources=1024, fits=len(data),
                   model='Fixed-reference Gaussian through quadratic order in dynamical phase differences. Edge weights cos(B a), pins m²/J + 12 - degree, connected G=0.01 K^-1.',
                   radius_policy='Keep endpoint physical slots and project retained links to Coulomb gauge on each induced graph.',
                   boundary='Nearest attainable fraction using complete outer radial layers; rho_cut is their inner cutoff.',
                   fit='Pooled log connected covariance versus 2 log angular chord - log(epsilon_i epsilon_j), epsilon_i=2 exp(-rho_i), all distinct source–target pairs. Error bars are one delete-one-source jackknife standard error.',
                   formula='Zero-field lattice Witten relation through h²: mu/(8 h²) = X + h² X(X+2)/5, X=Delta(Delta−2), h²=1/sqrt(5).',
                   cached_fits=186, newly_solved_fits=540)
    (OUT/'methods.json').write_text(json.dumps(methods,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--assemble-only',action='store_true')
    args = parser.parse_args()
    if not args.assemble_only:
        # Warm-start small and large balls together; each worker holds one radius.
        order = [5.00,5.50,5.45,5.05,5.35,5.25,5.40,5.10,5.30,5.15,5.20]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(measure,order))
    assemble()
