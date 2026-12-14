"""Replay archived 3D fits, optionally retaining the full measured Green columns.

Run from the repository root. Omitting a selector runs its entire archived grid.
A finite-field selection also computes its matched zero-field baseline.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'source/original'
RUN = ORIGINAL / 'r597_witten_scan/field_collapse_3d'
sys.path.insert(0, str(ORIGINAL))

from compute_three_magnetic_figures import jackknife_stderr, solve_sparse_lu_rows
from scalable_layout.r606_solver import FieldSolver
from export_layouts import PARENT, compact_wires, verify_parent
from correlator_radius_search.project import project


def load_graph(archive, n):
    prefix = f'N{n}_'
    u = archive[prefix+'edge_u']
    v = archive[prefix+'edge_v']
    adjacency = csr_matrix((np.ones(2*len(u)), (np.r_[u,v], np.r_[v,u])), shape=(n,n))
    graph = dict(n=n, A=adjacency, edge_u=u, edge_v=v, X=archive[prefix+'X'], deg=np.diff(adjacency.indptr))
    with np.load(PARENT) as parent:
        slots, _, _ = compact_wires(parent, archive[prefix+'master_ids'], archive[prefix+'parity'])
    np.testing.assert_array_equal(slots, archive[prefix+'slots_um'])
    phases, error = project(graph, slots)
    np.testing.assert_allclose(phases, archive[prefix+'phase_per_nT'], atol=max(error, 1e-11), rtol=0)
    probes = dict(ids=archive[prefix+'boundary_local'], source_ids=archive[prefix+'source_local'])
    return graph, probes, phases


def export_green(solver, mu, dest):
    """Write all targets x all sources. At B=0, expand every source explicitly."""
    k = solver.base.copy()
    k.setdiag(solver.diagonal + mu)
    lu, pr, pc, _ = solver._factor(k)
    lower, upper = lu.L, lu.U
    factors = (lower.indptr, lower.indices, lower.data, upper.indptr, upper.indices, upper.data, pr, pc)
    sources, targets = solver.original, solver.targets
    temp = dest.with_suffix('.tmp.npy')
    green = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float64,
                                     shape=(len(targets), len(sources)))
    for start in range(0, len(sources), solver.block_size):
        chunk = sources[start:start+solver.block_size]
        rhs = np.zeros((solver.n, len(chunk)))
        rhs[chunk, np.arange(len(chunk))] = 1.
        result = solve_sparse_lu_rows(*factors, rhs)
        result += solve_sparse_lu_rows(*factors, rhs-k@result)
        if np.max(abs(rhs-k@result)) > 1e-9 or not np.all(np.isfinite(result)):
            raise ArithmeticError('Green column residual check failed')
        green[:, start:start+len(chunk)] = .01*result[targets]
    green.flush()
    del green
    temp.replace(dest)


def fit_grid_point(graph, probes, phases, n, r, b, args):
    # Use exactly the input order of the recorded run. The original FieldSolver
    # performs the full positive-pair check and the pooled source-deletion fits.
    solver = FieldSolver(graph, phases, probes, b, r, block_size=48, predictor_cache_mib=400)
    name = f'h435_N{n}_B{b:.5f}'
    delta, replicates = [], []
    with np.load(RUN/'fits'/f'R{r:.2f}_B{b:.5f}.npz') as ref:
        mu = ref['mu']
        mask = (mu == args.m2_over_J) if args.m2_over_J is not None else np.ones(len(mu), dtype=bool)
        for m in mu[mask]:
            row = solver.fit(m, return_replicates=True)
            if row['status'] != 'positive_fit' or row['min_G'] <= 0:
                raise ArithmeticError(f'Unusable fit: N={n}, B={b}, mass={m}')
            delta.append(row['Delta'])
            replicates.append(row['source_replicates'])
            if args.raw:
                export_green(solver, m, args.out/f'{name}_mu{m:g}_G.npy')
        np.testing.assert_allclose(delta, ref['Delta'][mask], rtol=0, atol=2e-9)
        np.testing.assert_allclose(replicates, ref['replicates'][mask], rtol=0, atol=2e-9)
    np.savez_compressed(args.out/f'{name}.npz', mu=mu[mask], Delta=delta, replicates=replicates,
                        boundary_local=probes['ids'], source_local=probes['source_ids'])
    return mu[mask], np.asarray(delta), np.asarray(replicates)


def write_table(dest, rows):
    temp = dest.with_suffix('.tmp.csv')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)


def run(args, points):
    verify_parent()
    rows, envelopes = [], []
    with np.load(RUN/'layouts_and_samples.npz') as archive:
        for n, r in sorted({(int(p['N']),float(p['R'])) for p in points}):
            fields = {float(p['B_nT']) for p in points if int(p['N']) == n}
            graph, probes, phases = load_graph(archive, n)
            for b in sorted(fields | {0.}):
                mu, delta, reps = fit_grid_point(graph, probes, phases, n, r, b, args)
                if b == 0:
                    zero, zero_reps = delta, reps
                shift = (delta-zero)/zero
                paired = (reps-zero_reps)/zero_reps
                for j, m in enumerate(mu):
                    rows.append(dict(layout_id=f'h435_N{n}', N=n, B_nT=b, m2_over_J=m, delta=delta[j],
                                     delta_zero=zero[j], delta_se=jackknife_stderr(reps[j]),
                                     relative_shift=shift[j], relative_shift_se=jackknife_stderr(paired[j])))
                if args.m2_over_J is None:
                    i = np.argmax(abs(shift))
                    envelopes.append(dict(layout_id=f'h435_N{n}', N=n, B_nT=b, R_N=abs(shift[i]),
                                          R_N_se=jackknife_stderr(np.max(abs(paired), axis=0)),
                                          maximizing_m2_over_J=mu[i] if b else ''))
                print(f'N={n}, B={b:g} nT, {len(mu)} fits and jackknife replicates verified', flush=True)
    write_table(args.out/'recomputed_by_mass.csv', rows)
    if envelopes:
        write_table(args.out/'recomputed_max_relative_shift.csv', envelopes)


def main():
    with (RUN/'field_summary.csv').open() as f:
        grid = list(csv.DictReader(f))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--N', type=int, choices=sorted({int(p['N']) for p in grid}))
    parser.add_argument('--B-nT', type=float, help='Field in nT from the chosen archived grid')
    parser.add_argument('--m2-over-J', type=float, choices=np.arange(33)/8,
                        metavar='MU', help='One of the 33 masses (0 to 4 in steps of 0.125)')
    parser.add_argument('--out', type=Path, default=Path('reproduction'))
    parser.add_argument('--raw', action='store_true', help='Also save dense Green matrices. Allow 314 GB for a full sweep.')
    args = parser.parse_args()
    points = [p for p in grid if (args.N is None or int(p['N']) == args.N)
              and (args.B_nT is None or float(p['B_nT']) == args.B_nT)]
    if not points:
        parser.error('Selected field and size have no recorded point. See data/magnetic_max_relative_shift.csv.')
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        run(args, points)


if __name__ == '__main__':
    main()
