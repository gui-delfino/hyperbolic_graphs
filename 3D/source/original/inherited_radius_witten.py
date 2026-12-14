"""Boundary dimensions on nested subgraphs of the fixed R=5.39 layout."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

import compute_three_magnetic_figures as m
from inherited_radius_geometry import prepare_geometry


OUT = Path(__file__).resolve().parent / 'witten_inherited_R5p39'
TEMPERATURE = .01


def write_table(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def predictors(cx, probes):
    ids = probes['ids']
    src = probes['source_ids']
    xyz = cx['X'][:, 1:]
    directions = xyz[ids] / np.linalg.norm(xyz[ids], axis=1)[:, None]
    rho = np.arccosh(cx['X'][ids, 0])
    blocks = []
    for start in range(0, len(src), 48):
        loc = probes['source_positions'][start:start+48]
        chord = np.linalg.norm(directions[:, None, :] - directions[loc], axis=2)
        off = ids[:, None] != src[start:start+len(loc)]
        if np.any(chord[off] <= 0):
            raise ValueError('Distinct boundary vertices have coincident angular positions.')
        chord[~off] = 1.
        # x = 2 log(chord) - log(eps_i eps_j) with eps_i = 2 exp(-rho_i).
        x = 2*np.log(chord) + rho[:, None] + rho[loc] - np.log(4.)
        x[~off] = 0.
        blocks.append((start, loc, x, off))
    return blocks


def regression(sums):
    # Each column stores sufficient statistics for one source. Summing all
    # columns fits the pooled regression. Removing one yields its jackknife.
    total = sums.sum(axis=1)
    def slope(stats):
        n, x, y, xx, xy, _ = stats
        return (xy-x*y/n)/(xx-x*x/n)
    n, x, y, xx, xy, yy = total
    delta = -slope(total)
    replicas = -slope(total[:, None]-sums)
    r2 = (xy-x*y/n)**2 / ((xx-x*x/n)*(yy-y*y/n))
    return float(delta), float(m.jackknife_stderr(replicas)), float(r2), replicas


def mass_fit(cx, a, probes, blocks, field, mass, base_lambda):
    weights = np.cos(field*a)
    pins = m.pin_weights(cx, mass)
    K = m.weighted_kernel(cx, weights, pins)
    lam = base_lambda + mass
    row = dict(R=cx['ball'].radius, B_nT=field, mu=mass, model='fixed_reference_gaussian',
               Delta_Witten=float(m.h3_lattice_delta(mass, 1)), Delta=None,
               Delta_jackknife_stderr=None, r_squared=None, status='unstable_Hessian',
               lambda_min=lam)
    if lam < 1.e-9:
        return row, None
    lu = splu(K, permc_spec='MMD_AT_PLUS_A')
    D = cx['D']
    force = np.asarray(D.T @ np.sin(field*a)).ravel()
    mean = lu.solve(force)
    L,U = lu.L, lu.U
    triangular = (L.indptr,L.indices,L.data,U.indptr,U.indices,U.data,lu.perm_r,lu.perm_c)
    ids,sources = probes['ids'],probes['source_ids']
    n_sources = len(sources)
    sums = np.zeros((6,n_sources))
    source_block = np.empty((n_sources,n_sources))
    negatives = zeros = 0
    residual = 0.
    min_g = np.inf
    check_error = None
    for start,loc,x,off in blocks:
        stop = start+len(loc)
        rhs = np.zeros((cx['n'],len(loc)))
        rhs[sources[start:stop],np.arange(len(loc))] = 1.
        sol = m.solve_sparse_lu_rows(*triangular,rhs)
        sol += m.solve_sparse_lu_rows(*triangular,rhs-K@sol)
        residual = max(residual,float(np.max(np.abs(K@sol-rhs))))
        g = TEMPERATURE*sol[ids]
        if not np.isfinite(g).all():
            raise ArithmeticError('Nonfinite signed covariance')
        source_block[:,start:stop] = g[probes['source_positions']]
        if start == 0:
            independent = lu.solve(rhs[:,0])
            independent += lu.solve(rhs[:,0]-K@independent)
            check_error = float(np.max(np.abs(independent-sol[:,0])))
        min_g = min(min_g, float(np.min(g,where=off,initial=np.inf)))
        negatives += int(np.count_nonzero((g<0)&off))
        zeros += int(np.count_nonzero((g==0)&off))
        if negatives+zeros == 0:
            y = np.log(g)
            y[~off] = 0.
            sums[:,start:stop] = (off.sum(axis=0),x.sum(axis=0),y.sum(axis=0),
                                 np.einsum('ij,ij->j',x,x),np.einsum('ij,ij->j',x,y),
                                 np.einsum('ij,ij->j',y,y))
    reciprocity = float(np.max(np.abs(source_block-source_block.T))/np.max(np.abs(source_block)))
    if max(residual, check_error, reciprocity)>1.e-9:
        raise ArithmeticError('Independent covariance verification failed')
    maxmean = float(np.max(np.abs(mean[pins>0])))
    maxdiff = float(np.max(np.abs(D@mean)))
    thermal = float(np.sqrt(2*TEMPERATURE/lam))
    row.update(n_pairs=(len(ids)-1)*n_sources, negative_pairs=negatives,zero_pairs=zeros,min_G=min_g,
               linear_residual=residual,scipy_solve_discrepancy=check_error,
               reciprocity_error=reciprocity,max_abs_mean_pinned=maxmean,max_abs_mean_edge=maxdiff,
               thermal_bound=thermal,small_phase_checks_passed=max(maxmean,maxdiff,thermal)<=.35)
    if negatives+zeros:
        row['status']='nonpositive'
        return row,None
    delta,se,r2,replicas = regression(sums)
    row.update(Delta=delta,Delta_jackknife_stderr=se,r_squared=r2,status='positive_fit')
    return row,replicas


def run_radius(task):
    radius,fields,masses,out = task
    with threadpool_limits(limits=1):
        cx,a,probes,meta = prepare_geometry(radius)
        meta.update(boundary_percent=100*meta['boundary_fraction'],rho_outer_width=meta['boundary_shell_width'])
        folder=out/f'R_{radius:.4f}'
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'geometry_summary.json').write_text(json.dumps(meta,indent=2)+'\n')
        np.savez_compressed(folder/'nested_layout_and_probes.npz',
                            master_slots=cx['physical_wire_slot'],parent_vertex_ids=cx['parent_vertex_ids'],
                            parent_edge_ids=cx['parent_edge_ids'],a_per_nT=a,**probes)
        blocks=predictors(cx,probes)
        rows=[]
        replicas={}
        for field in fields:
            K0=m.weighted_kernel(cx,np.cos(field*a),m.pin_weights(cx,0))
            lam,error,_=m.smallest_eigenpair(K0)
            if error>1.e-7:
                raise ArithmeticError('Eigenpair check failed')
            for mass in masses:
                row,rep=mass_fit(cx,a,probes,blocks,field,mass,lam)
                rows.append(row)
                if rep is not None:
                    replicas[f'B{field:g}_mu{mass:g}']=rep
        write_table(folder/'results.csv',rows)
        np.savez_compressed(folder/'jackknife.npz',**replicas)
        print(f'R={radius:.4f} completed {len(rows)} cases',flush=True)
        return meta, rows


def assemble(out, radii, masses, fields):
    """Build figures and verify the saved measurements against the requested grid."""
    from inherited_radius_witten_plot import draw
    all_rows = []
    shells = []
    for radius in radii:
        folder = out/f'R_{radius:.4f}'
        meta = json.loads((folder/'geometry_summary.json').read_text())
        shells.append(meta)
        with (folder/'results.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        expected = {(field, mass) for field in fields for mass in masses}
        assert len(rows) == len(expected)
        assert {(float(r['B_nT']),float(r['mu'])) for r in rows} == expected
        with np.load(folder/'jackknife.npz') as jack:
            for r in rows:
                field,mass = float(r['B_nT']),float(r['mu'])
                # The analytic reference can be changed without refitting data.
                r['Delta_Witten'] = float(m.h3_lattice_delta(mass, 1))
                if r['status'] == 'positive_fit':
                    assert int(r['negative_pairs']) == int(r['zero_pairs']) == 0
                    assert int(r['n_pairs']) == (meta['n_targets']-1)*meta['n_sources']
                    reps = jack[f'B{field:g}_mu{mass:g}']
                    np.testing.assert_allclose(float(r['Delta_jackknife_stderr']),
                                               m.jackknife_stderr(reps),atol=1.e-12)
        write_table(folder/'results.csv',rows)
        all_rows.extend(rows)
    assert len({r['parent_layout_sha256'] for r in shells}) == 1
    write_table(out/'results.csv',all_rows)
    write_table(out/'shells.csv',shells)
    details = dict(radii=radii,fields_nT=fields,masses=masses,temperature_over_J=TEMPERATURE,
                   pitch_microns=1, target_boundary_fraction=.873,
                   layout='Fixed physical row and column slots of R=5.39, with gaps on smaller graphs.',
                   phases='Coulomb projection of inherited raw links on each induced graph, with ground reference following the projected gauge.',
                   expansion='Through quadratic order about zero phase difference u=Dphi. E/J = const - sum_e sin(a_e) u_e + (1/2) sum_e cos(a_e) u_e^2 + (1/2) sum_i p_i phi_i^2.',
                   pin_weights='p_i = m^2/J + 12 - degree_i',
                   connected_covariance='G = (T/J) K^-1 with K=D.T diag(cos(a)) D + diag(p). Quadratic mean satisfies K mean = D.T sin(a).',
                   witten='Zero-field H^3 lattice reference through h^2: mu/(8 h^2)=X+h^2 X(X+2)/5, X=Delta(Delta-2), h^2=1/sqrt(5), Delta>=2.',
                   regression='Pooled OLS log(G) = intercept - Delta [2 log(chord) - log(epsilon_i epsilon_j)], epsilon=2 exp(-rho). All off-diagonal target-source pairs at positive signed G; reject the whole case on any nonpositive pair.',
                   error_bars='Delete one source at a time with every target retained.',
                   n_cases=len(all_rows),n_accepted=sum(r['status']=='positive_fit' for r in all_rows))
    (out/'methods.json').write_text(json.dumps(details,indent=2)+'\n')
    return draw(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--radii',nargs='+',type=float,required=True)
    parser.add_argument('--fields',nargs='+',type=float,default=[1.])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--mass-step',type=float,default=.125)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--per-radius-only',action='store_true')
    parser.add_argument('--assemble-only',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    masses=np.arange(0.,4.+args.mass_step/2,args.mass_step).tolist()
    tasks=[(r,args.fields,masses,args.out) for r in args.radii]
    if not args.assemble_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_radius,tasks))
    if not args.per_radius_only:
        print(assemble(args.out,args.radii,masses,args.fields),flush=True)


if __name__=='__main__':
    main()
