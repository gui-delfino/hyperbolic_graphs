"""Radius safety scan for the user-selected Coulomb-gauge Gaussian model.

Run with PYTHONPATH=.python-deps /usr/bin/python3 scan_coulomb_radius.py.
The ground reference follows the Coulomb choice; this is not the fixed-zero
raw-ground model in compute_fixed_wire_gauge_map.py. All saved correlators
are signed connected covariances, G=(T/J) K^-1.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, eigsh
from threadpoolctl import threadpool_limits

import compute_three_magnetic_figures as m


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'coulomb_radius_safety_1nT'
WORKER = {}


def initialize_worker(cx,a,p,folder):
    WORKER.update(cx=cx,a=a,p=p,folder=folder,guard=threadpool_limits(limits=1))


def evaluate_worker(task):
    field,mass=task
    return evaluate(WORKER['cx'],WORKER['a'],WORKER['p'],field,mass,WORKER['folder'])


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def export_tables(folder):
    tables={'radius_summary':[json.loads(p.read_text()) for p in sorted(folder.glob('R_*/summary.json'))],
            'cases':[json.loads(p.read_text()) for p in sorted(folder.glob('R_*/mu*_B*.json'))]}
    for name,table in tables.items():
        if not table:
            continue
        table.sort(key=lambda r:(r['R'],r.get('B_nT',0),r.get('mu',0)))
        keys=list(dict.fromkeys(key for row in table for key in row))
        with (folder/(name+'.csv')).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=keys)
            writer.writeheader();writer.writerows(table)


def load_radius(radius):
    source = ROOT / 'results_aggressive'
    available = sorted(float(p.name[2:]) for p in source.glob('R_*') if p.is_dir())
    reference = min(r for r in available if r >= radius - 1.e-10)
    folder = source / f'R_{reference:.4f}'
    with np.load(source / 'master_geometry.npz') as data:
        master_x = data['X'].copy()
    with np.load(folder / 'layout.npz') as data:
        oldids = data['master_vertex_ids'].copy()
        oldrows, oldcols = data['rows'].copy(), data['cols'].copy()
    ids = oldids[master_x[oldids, 0] <= np.cosh(radius) * (1 + 1.e-12)]
    lookup = np.full(len(master_x), -1, dtype=np.int64)
    lookup[ids] = np.arange(len(ids))
    oldlocal = np.flatnonzero(lookup[oldids] >= 0)
    A = sp.load_npz(folder / 'adjacency.npz')[oldlocal][:, oldlocal].tocsr()
    rows = lookup[oldids[oldrows]]
    cols = lookup[oldids[oldcols]]
    rows, cols = rows[rows >= 0], cols[cols >= 0]
    n = len(ids)
    if connected_components(A)[0] != 1:
        raise ValueError('Disconnected retained ball.')
    parity = np.empty(n, dtype=np.int64)
    parity[rows], parity[cols] = 0, 1
    rows0, cols0 = np.sort(rows), np.sort(cols)
    deg = np.diff(A.indptr)
    edge_u = np.repeat(rows0, deg[rows0])
    edge_v = np.concatenate([A.indices[A.indptr[v]:A.indptr[v+1]] for v in rows0])
    D = sp.csr_matrix((np.tile([1., -1.], len(edge_u)),
                      (np.repeat(np.arange(len(edge_u)), 2),
                       np.column_stack((edge_u, edge_v)).ravel())), shape=(len(edge_u), n))
    if np.any(parity[edge_u] == parity[edge_v]):
        raise ValueError('Not bipartite.')
    with np.load(folder / 'plaquettes.npz') as data:
        faces = lookup[oldids[data['F']]]
        faces = faces[np.all(faces >= 0, axis=1)]
    ei = {(int(u), int(v)): k for k, (u, v) in enumerate(zip(edge_u, edge_v))}
    eface = np.array([[ei[(int(u), int(v))] for u, v in
                       [(r1,c1), (r1,c2), (r2,c2), (r2,c1)]]
                      for r1,r2,c1,c2 in faces])
    C = sp.csr_matrix((np.tile([1., -1., 1., -1.], len(faces)),
                      (np.repeat(np.arange(len(faces)), 4), eface.ravel())),
                     shape=(len(faces), len(edge_u)))
    if (C @ D).nnz:
        raise AssertionError('Face boundary identity failed.')
    ball = m.HoneycombBall(A, master_x[ids], float(radius), {})
    cx = dict(A=A, D=D, C=C, F=faces, n=n, X=ball.X, ball=ball,
              rows0=rows0, cols0=cols0, parity=parity, deg=deg,
              edge_u=edge_u, edge_v=edge_v)
    return cx, rows, cols, ids


def coulomb_connection(cx, rows, cols, spacing_m=1.e-6):
    pos = m.positions(cx, rows, cols)
    factor = 2*np.pi*1.e-9*spacing_m**2/m.PHI0
    raw = factor*(pos[cx['edge_u']]-(len(rows)-1)/2)*(pos[cx['edge_v']]-(len(cols)-1)/2)
    D = cx['D']
    L = (D.T @ D).tocsc()
    lu = splu(L[1:,1:])
    shift = np.zeros(cx['n'])
    rhs = np.asarray(D.T @ raw).ravel()
    shift[1:] = lu.solve(rhs[1:])
    # Iterative refinement suppresses accumulated errors in the removed mode.
    shift[1:] += lu.solve((rhs - L @ shift)[1:])
    a = raw-D@shift
    f = cx['F']
    signed = (pos[f[:,1]]-pos[f[:,0]])*(pos[f[:,3]]-pos[f[:,2]])
    checks = dict(coulomb_divergence=float(np.max(np.abs(D.T@a))),
                  stokes_error=float(np.max(np.abs(cx['C']@a-factor*signed))),
                  max_abs_phase_per_nT=float(np.max(np.abs(a))),
                  l2_phase_norm=float(np.linalg.norm(a)),
                  max_face_phase_per_nT=float(factor*np.max(np.abs(signed))))
    assert max(checks['coulomb_divergence'],checks['stokes_error']) < 1.e-8
    return np.asarray(a), shift, checks


def sources(cx, n_sources=1024):
    # Same matched radial quotas and deterministic selection as the earlier
    # uniform-matched-2048 design, without allocating all pair distances.
    rho, X = cx['ball'].rho, cx['X']
    radius = cx['ball'].radius
    ids = np.flatnonzero((rho >= radius-1.05) & (rho <= radius+1.e-10) & (rho > 0))
    xyz = np.round(X[ids,1:],8)
    ids = ids[np.lexsort((xyz[:,2],xyz[:,1],xyz[:,0]))]
    directions = X[ids,1:]/np.linalg.norm(X[ids,1:],axis=1)[:,None]
    reference = np.sort(np.random.default_rng(124).choice(len(ids),64,replace=False))
    radii, layer = np.unique(np.round(rho[ids],7),return_inverse=True)
    desired = np.bincount(layer[reference],minlength=len(radii))*8
    capacity = np.bincount(layer,minlength=len(radii))//4
    quota = np.minimum(desired,capacity)
    for k in np.flatnonzero(desired>quota):
        missing = int(desired[k]-quota[k])
        for target in np.argsort(np.abs(radii-radii[k]),kind='stable'):
            amount = min(missing,int(capacity[target]-quota[target]))
            if amount <= 0:
                continue
            quota[target] += amount
            missing -= amount
            if not missing:
                break
        if missing:
            raise ValueError('Insufficient radial capacity for matched sources.')
    if n_sources != 1024:
        raise ValueError('This scan preserves the prior 1024-source design.')
    quota *= 2
    slots = np.sort(np.concatenate([np.flatnonzero(layer==k)[:int(q)] for k,q in enumerate(quota)]))
    srcpos = m.uniform_source_positions(directions,slots,rho[ids])
    return dict(ids=ids,source_ids=ids[srcpos],source_positions=srcpos)


def evaluate(cx, a, p, field, mass, folder, save_G=False):
    tag = f'mu{mass:.6f}_B{field:.9f}'
    cache = folder / (tag+'.json')
    if cache.exists():
        return json.loads(cache.read_text())
    weights = np.cos(field*a)
    K = m.weighted_kernel(cx, weights, m.pin_weights(cx,mass))
    lam, error, stable = m.smallest_eigenpair(K)
    row = dict(R=cx['ball'].radius,B_nT=float(field),mu=float(mass),
               min_edge_weight=float(weights.min()),negative_edges=int(np.count_nonzero(weights<0)),
               lambda_min=lam,eigen_residual=error,stable=bool(stable),
               status='not_run',negative_pairs=None,zero_pairs=None,min_G=None,
               n_targets=len(p['ids']),n_sources=len(p['source_ids']),
               n_pairs=len(p['ids'])*len(p['source_ids'])-len(p['source_ids']))
    if not stable:
        row['status']='indefinite_Hessian'
        write_json(cache,row)
        return row
    lu = splu(K,permc_spec='MMD_AT_PLUS_A')
    mean = lu.solve(np.asarray(cx['D'].T@np.sin(field*a)).ravel())
    maxpin = float(np.max(np.abs(mean[m.pin_weights(cx,mass)>0])))
    maxedge = float(np.max(np.abs(cx['D']@mean)))
    thermal = float(np.sqrt(.02/lam))
    row.update(max_abs_mean_pinned=maxpin,max_abs_mean_edge=maxedge,
               thermal_edge_bound=thermal,control_certified=bool(max(maxpin,maxedge,thermal)<=.35))
    L,U = lu.L,lu.U
    triangular = (L.indptr,L.indices,L.data,U.indptr,U.indices,U.data,lu.perm_r,lu.perm_c)
    G = np.empty((len(p['ids']),len(p['source_ids'])))
    maxres = 0.
    for first in range(0,len(p['source_ids']),64):
        last = min(first+64,len(p['source_ids']))
        rhs = np.zeros((cx['n'],last-first))
        rhs[p['source_ids'][first:last],np.arange(last-first)]=1.
        sol = m.solve_sparse_lu_rows(*triangular,rhs)
        sol += m.solve_sparse_lu_rows(*triangular,rhs-K@sol)
        G[:,first:last]=.01*sol[p['ids']]
        maxres=max(maxres,float(np.max(np.abs(K@sol-rhs))))
    off = p['ids'][:,None] != p['source_ids'][None,:]
    negative = int(np.count_nonzero((G<0)&off))
    zero = int(np.count_nonzero((G==0)&off))
    masked = np.where(off,G,np.inf)
    i,j=np.unravel_index(np.argmin(masked),G.shape)
    block=G[p['source_positions']]
    reciprocity=float(np.max(np.abs(block-block.T))/np.max(np.abs(block)))
    assert maxres<1.e-9 and reciprocity<1.e-8 and np.isfinite(G).all()
    row.update(negative_pairs=negative,zero_pairs=zero,min_G=float(G[i,j]),
               min_target_id=int(p['ids'][i]),min_source_id=int(p['source_ids'][j]),
               linear_residual=maxres,reciprocity_error=reciprocity,
               status='positive' if negative+zero==0 else 'nonpositive_correlator')
    if save_G:
        np.savez_compressed(folder/(tag+'_signed_G.npz'),G=G,**p)
    # Verify the worst pair with SciPy independently of the Numba path.
    rhs=np.zeros(cx['n']);rhs[p['source_ids'][j]]=1.
    independent=lu.solve(rhs);independent+=lu.solve(rhs-K@independent)
    discrepancy=abs(float(.01*independent[p['ids'][i]])-row['min_G'])
    row['independent_worst_pair_error']=float(discrepancy)
    assert discrepancy<1.e-15
    write_json(cache,row)
    return row


def scan(radii, masses, fields, refine=False, rounds=12, proposals=64, layout_dir=None,workers=1):
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'configuration.json',dict(
        radii=list(map(float,radii)),masses=list(map(float,masses)),fields_nT=list(map(float,fields)),
        spacing_m=1.e-6,temperature_over_J=.01,outer_shell_width=1.05,n_sources=1024,
        source_selection='uniform-matched-2048',connection='discrete Coulomb minimum L2',
        ground_choice='zero in Coulomb variables; induced raw ground phases B*lambda',
        K='D.T diag(cos(B*a_C)) D + diag(mu+12-degree)',
        safety_certificate='max |a_C| * Bmax < pi/2 implies all-pair positive G for every mu>=0',
        qualification='Heuristic wire ordering; no global maximum radius certificate.'))
    summaries=[];cases=[]
    for radius in radii:
        start=perf_counter()
        folder=OUT/f'R_{radius:.4f}'
        folder.mkdir(exist_ok=True)
        cx,rows,cols,masterids=load_radius(radius)
        a,shift,checks=coulomb_connection(cx,rows,cols)
        initial=checks.copy()
        if layout_dir is not None:
            path=Path(layout_dir)/f'R_{radius:.4f}.npz'
            if not path.exists():
                path=Path(layout_dir)/f'R_{radius:.4f}'/'layout.npz'
            with np.load(path) as saved:
                rows,cols=saved['rows'].copy(),saved['cols'].copy()
            if not (np.array_equal(np.sort(rows),cx['rows0']) and
                    np.array_equal(np.sort(cols),cx['cols0'])):
                raise ValueError('Imported layout uses different vertex IDs or bipartitions.')
            a,shift,checks=coulomb_connection(cx,rows,cols)
            if path.with_suffix('.json').exists():
                write_json(folder/'imported_optimization_report.json',
                           json.loads(path.with_suffix('.json').read_text()))
        if refine:
            from coulomb_layout import refine_coulomb_layout
            result=refine_coulomb_layout(cx,rows,cols,seed=2801+int(1000*radius),
                                         rounds=rounds,proposals=proposals)
            rows,cols=result['rows'],result['cols']
            a,shift,checks=coulomb_connection(cx,rows,cols)
            write_json(folder/'optimization_history.json',result['history'])
            write_json(folder/'optimization_report.json',result['report'])
        layout_path=folder/'layout.npz'
        # Results are tied to this layout: refuse to reuse a different cached one.
        if layout_path.exists():
            with np.load(layout_path) as old:
                if not np.array_equal(old['rows'],rows) or not np.array_equal(old['cols'],cols):
                    raise ValueError('Output already contains a different layout; choose a new --out.')
        np.savez_compressed(layout_path,rows=rows,cols=cols,a_per_nT=a,
                            gauge_shift_per_nT=shift,master_vertex_ids=masterids)
        np.savez_compressed(folder/'geometry.npz',X=cx['X'],radius=radius)
        sp.save_npz(folder/'adjacency.npz',cx['A'])
        if (folder/'probes.npz').exists():
            with np.load(folder/'probes.npz') as data:
                p={key:data[key].copy() for key in data.files}
        else:
            p=sources(cx)
            np.savez_compressed(folder/'probes.npz',**p)
        guaranteed=float(np.pi/(2*checks['max_abs_phase_per_nT']))
        summary=dict(R=float(radius),n_vertices=cx['n'],n_edges=len(a),
                     initial_max_abs_phase_per_nT=initial['max_abs_phase_per_nT'],
                     **checks,B_all_edges_positive_nT=guaranteed,
                     all_pair_positive_through_1nT=bool(guaranteed>1),
                     n_targets=len(p['ids']),n_sources=len(p['source_ids']))
        print(f'R={radius:.4f}: n={cx["n"]}, maxa={checks["max_abs_phase_per_nT"]:.7f}, '
              f'all-pair safe B<{guaranteed:.7f} nT',flush=True)
        tasks=[(float(field),float(mass)) for field in fields for mass in masses]
        if workers>1:
            with ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker,
                                     initargs=(cx,a,p,folder)) as pool:
                results=[]
                futures=[pool.submit(evaluate_worker,task) for task in tasks]
                for future in as_completed(futures):
                    row=future.result()
                    results.append(row)
                    print(f'  B={row["B_nT"]:g}, mu={row["mu"]:g}: {row["status"]}, '
                          f'negative={row["negative_pairs"]}, minG={row["min_G"]}',flush=True)
        else:
            results=[]
            for field,mass in tasks:
                row=evaluate(cx,a,p,field,mass,folder)
                results.append(row)
                print(f'  B={field:g}, mu={mass:g}: {row["status"]}, '
                      f'negative={row["negative_pairs"]}, minG={row["min_G"]}',flush=True)
        for row in sorted(results,key=lambda r:(r['B_nT'],r['mu'])):
            cases.append(row)
        summary['seconds']=perf_counter()-start
        summaries.append(summary)
        write_json(folder/'summary.json',summary)
        export_tables(OUT)
    return summaries,cases


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--radii',type=float,nargs='+',default=[5.,5.3,5.35,5.4,5.45,5.5])
    parser.add_argument('--masses',type=float,nargs='+',default=[0.,2.25,4.])
    parser.add_argument('--fields',type=float,nargs='+',default=[1.])
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--refine',action='store_true')
    parser.add_argument('--rounds',type=int,default=12)
    parser.add_argument('--proposals',type=int,default=64)
    parser.add_argument('--layout-dir',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    OUT=args.out.resolve()
    with threadpool_limits(limits=1):
        scan(args.radii,args.masses,args.fields,args.refine,args.rounds,args.proposals,args.layout_dir,args.workers)
