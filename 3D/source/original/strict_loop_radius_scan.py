"""Optimize loop areas, freeze each layout, THEN project to Coulomb gauge.

No Coulomb-phase objective or correlator enters layout selection. The frozen
permutation and signed-area hashes are checked throughout the magnetic stage.
Uses the same 1 um spacing, pinned Gaussian, and probes as the previous scan.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from aggressive_layout import AggressiveConfig, refine_layout
from honeycomb import list_csr
from wire_layout import signed_areas
from scan_coulomb_radius import (ROOT, load_radius, coulomb_connection, write_json,
                                sources, evaluate, initialize_worker, evaluate_worker)


OUT=ROOT/'strict_loop_first_radius_1nT'


def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a,dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def radius_layers():
    with np.load(ROOT/'results_aggressive'/'master_geometry.npz') as data:
        rho=np.arccosh(np.maximum(1.,data['X'][:,0]))
    groups={}
    for r in rho:
        if 5.<r<=5.5:
            groups.setdefault(round(float(r),8),[]).append(float(r))
    bounds=[(min(v),max(v)) for _,v in sorted(groups.items())]
    starts=[(5.,5.)]+bounds
    rows=[]
    for i,(lo,hi) in enumerate(starts):
        radius=5. if i==0 else float(np.ceil((hi+1.e-8)*1.e6)/1.e6)
        upper=bounds[i][0] if i<len(bounds) else None
        rows.append(dict(radius=radius,graph_radius_lower=lo,
                         graph_radius_upper_exclusive=upper))
    return rows


def folder_for(out,radius):
    return Path(out)/f'R_{radius:.6f}'


def add_face_incidence(cx):
    vf=[[] for _ in range(cx['n'])]
    for f,vertices in enumerate(cx['F']):
        for v in vertices:
            vf[v].append(f)
    cx['vf_ptr'],cx['vf_ids']=list_csr(vf)


def pure_area_seeds(cx,master_ids):
    """Use only the original, documented area-optimization datasets."""
    seeds=[]
    for source in ('results','results_aggressive'):
        for p in sorted((ROOT/source).glob('R_*/layout.npz')):
            with np.load(p) as data:
                ids=data['master_vertex_ids']
                lookup=np.full(max(int(ids.max()),int(master_ids.max()))+1,-1,dtype=np.int64)
                lookup[master_ids]=np.arange(len(master_ids))
                if not np.all(np.isin(master_ids,ids)):
                    continue
                rows=lookup[ids[data['rows']]];cols=lookup[ids[data['cols']]]
                rows,cols=rows[rows>=0],cols[cols>=0]
            if not (np.array_equal(np.sort(rows),cx['rows0']) and
                    np.array_equal(np.sort(cols),cx['cols0'])):
                continue
            seeds.append((rows,cols,str(p.relative_to(ROOT))))
    scale=float(min(np.abs(signed_areas(cx,r,c)).max() for r,c,_ in seeds))
    def key(candidate):
        r,c,_=candidate
        a=np.abs(signed_areas(cx,r,c));z=a/scale
        return int(a.max()),float(np.sum(z*z+8*z**8))
    seeds.sort(key=key)
    unique=[];seen=set()
    for candidate in seeds:
        h=digest(candidate[0],candidate[1])
        if h not in seen:
            unique.append(candidate);seen.add(h)
    return unique


def optimize_radius(radius,out=OUT,cfg=None):
    cfg=cfg or AggressiveConfig(seed=620001+int(round(radius*1.e6)),cycles=8,
                                epochs=120,moves_per_epoch=10000,
                                polish_moves=200000,insertion_trials=2500)
    folder=folder_for(out,radius);folder.mkdir(parents=True,exist_ok=True)
    frozen=folder/'frozen_layout.npz'
    if frozen.exists():
        report=json.loads((folder/'loop_optimization.json').read_text())
        if report['configuration']!=asdict(cfg):
            raise ValueError('Frozen result has a different area budget; use a new output folder.')
        return report
    start=perf_counter()
    cx,_,_,ids=load_radius(radius)
    add_face_incidence(cx)
    candidates=pure_area_seeds(cx,ids)
    # The three strongest distinct seeds are ranked by loop areas only.
    chosen=candidates[:3]
    result=refine_layout(cx,cfg,warm_start=(chosen[0][0],chosen[0][1]),
                         extra_seeds=[(r,c) for r,c,_ in chosen[1:]],verbose=False)
    rows,cols=result['rows'],result['cols']
    areas=signed_areas(cx,rows,cols)
    baseline=int(np.abs(signed_areas(cx,chosen[0][0],chosen[0][1])).max())
    assert int(np.abs(areas).max())<=baseline
    layout_hash=digest(rows,cols,areas)
    report=dict(radius=float(radius),n_vertices=cx['n'],n_edges=len(cx['edge_u']),
                n_faces=len(areas),configuration=asdict(cfg),
                candidate_selection='max absolute original-loop area; sum z^2+8z^8 breaks ties',
                seed_sources=[label for _,_,label in chosen],
                baseline_max_area_um2=baseline,max_area_um2=int(np.abs(areas).max()),
                frozen_layout_sha256=layout_hash,optimization_seconds=perf_counter()-start,
                no_coulomb_objective=True,no_magnetic_feedback=True,
                wire_order_frozen_before_projection=True,report=result['report'])
    # This is the final and only layout emitted by stage 1. No phases exist yet.
    np.savez_compressed(frozen,rows=rows,cols=cols,signed_area_grid=areas,
                        master_vertex_ids=ids,radius=radius,layout_sha256=layout_hash)
    np.savez_compressed(folder/'geometry.npz',X=cx['X'],radius=radius)
    sp.save_npz(folder/'adjacency.npz',cx['A'])
    write_json(folder/'loop_optimization.json',report)
    write_json(folder/'loop_optimization_history.json',result['history'])
    print(f'FROZEN R={radius:.6f}: {cx["n"]} vertices; max loop {baseline:,} -> '
          f'{report["max_area_um2"]:,} um2',flush=True)
    return report


def load_frozen(radius,out=OUT):
    folder=folder_for(out,radius)
    cx,_,_,ids=load_radius(radius)
    with np.load(folder/'frozen_layout.npz') as data:
        rows,cols=data['rows'].copy(),data['cols'].copy()
        areas=data['signed_area_grid'].copy()
        expected=str(data['layout_sha256'])
        np.testing.assert_array_equal(ids,data['master_vertex_ids'])
    if digest(rows,cols,areas)!=expected:
        raise AssertionError('Frozen-layout hash mismatch.')
    np.testing.assert_array_equal(signed_areas(cx,rows,cols),areas)
    # Read-only arrays also make accidental reordering fail immediately.
    rows.flags.writeable=False;cols.flags.writeable=False
    return cx,rows,cols,areas,expected


def project_radius(radius,out=OUT):
    folder=folder_for(out,radius)
    cx,rows,cols,areas,expected=load_frozen(radius,out)
    a,shift,checks=coulomb_connection(cx,rows,cols)
    assert digest(rows,cols,signed_areas(cx,rows,cols))==expected
    limit=float(np.pi/(2*np.max(np.abs(a))))
    np.savez_compressed(folder/'coulomb_connection.npz',a_per_nT=a,
                        gauge_shift_per_nT=shift,frozen_layout_sha256=expected)
    loop=json.loads((folder/'loop_optimization.json').read_text())
    summary=dict(R=float(radius),n_vertices=cx['n'],n_edges=len(a),
                 max_area_um2=loop['max_area_um2'],**checks,
                 B_positive_edge_limit_nT=limit,
                 certified_all_pairs_all_masses_0_to_4_through_1nT=bool(limit>1.),
                 frozen_layout_sha256=expected,freeze_check_passed=True,
                 status='certified_positive' if limit>1 else 'requires_signed_correlator_check')
    for layer in radius_layers():
        if abs(layer['radius']-radius)<1.e-10:
            summary.update(graph_radius_lower=layer['graph_radius_lower'],
                           graph_radius_upper_exclusive=layer['graph_radius_upper_exclusive'])
            break
    write_json(folder/'summary.json',summary)
    print(f'PROJECTED R={radius:.6f}: maxa={np.max(np.abs(a)):.9f}; '
          f'positive-edge B<{limit:.9f} nT; freeze hash OK',flush=True)
    return summary


def evaluate_radius(radius,masses=(0.,2.25,4.),fields=(1.,),out=OUT,workers=1):
    folder=folder_for(out,radius)
    cx,rows,cols,areas,expected=load_frozen(radius,out)
    with np.load(folder/'coulomb_connection.npz') as data:
        a=data['a_per_nT'].copy()
        assert str(data['frozen_layout_sha256'])==expected
    casefolder=folder/'cases';casefolder.mkdir(exist_ok=True)
    if (folder/'probes.npz').exists():
        with np.load(folder/'probes.npz') as data:
            p={k:data[k].copy() for k in data.files}
    else:
        p=sources(cx)
        np.savez_compressed(folder/'probes.npz',**p)
    tasks=[(float(b),float(mu)) for b in fields for mu in masses]
    results=[]
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker,
                                 initargs=(cx,a,p,casefolder)) as pool:
            futures=[pool.submit(evaluate_worker,task) for task in tasks]
            for future in as_completed(futures):
                row=future.result();results.append(row)
                print(f'CHECK R={radius:.6f} mu={row["mu"]:g} B={row["B_nT"]:g}: '
                      f'{row["status"]}, negatives={row["negative_pairs"]}',flush=True)
    else:
        for field,mass in tasks:
            row=evaluate(cx,a,p,field,mass,casefolder)
            results.append(row)
            print(f'CHECK R={radius:.6f} mu={mass:g} B={field:g}: '
                  f'{row["status"]}, negatives={row["negative_pairs"]}',flush=True)
    # Both in-memory and persisted layouts must be unchanged after all solves.
    assert digest(rows,cols,signed_areas(cx,rows,cols))==expected
    _,saved_rows,saved_cols,saved_areas,saved_hash=load_frozen(radius,out)
    assert saved_hash==expected==digest(saved_rows,saved_cols,saved_areas)
    summary=json.loads((folder/'summary.json').read_text())
    allcases=[json.loads(q.read_text()) for q in sorted(casefolder.glob('mu*_B*.json'))]
    summary.update(n_sources=len(p['source_ids']),n_targets=len(p['ids']),
                   n_sampled_pairs_per_mass=len(p['ids'])*len(p['source_ids'])-len(p['source_ids']),
                   computed_masses_at_1nT=sorted(r['mu'] for r in allcases if r['B_nT']==1.),
                   freeze_check_after_covariance=True)
    failing=[r for r in allcases if r['status']!='positive']
    if failing:
        summary['status']=failing[0]['status']
        summary['failing_masses_at_1nT']=[r['mu'] for r in failing if r['B_nT']==1.]
        assert not summary['certified_all_pairs_all_masses_0_to_4_through_1nT']
    elif summary['certified_all_pairs_all_masses_0_to_4_through_1nT']:
        summary['status']='certified_positive'
    else:
        summary['status']='sampled_positive_without_continuum_certificate'
    write_json(folder/'summary.json',summary)
    export_tables(out)
    return sorted(results,key=lambda r:(r['B_nT'],r['mu']))


def export_tables(out=OUT):
    out=Path(out)
    for name,pattern in [('radius_summary','R_*/summary.json'),
                         ('signed_correlator_cases','R_*/cases/mu*_B*.json')]:
        table=[json.loads(p.read_text()) for p in sorted(out.glob(pattern))]
        if not table:
            continue
        table.sort(key=lambda r:(r['R'],r.get('B_nT',0),r.get('mu',0)))
        keys=list(dict.fromkeys(k for row in table for k in row))
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(table)


def manifest(out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    value=dict(workflow=['optimize original-loop areas','save and freeze layout',
                         'Coulomb projection without reordering','signed covariance checks'],
               spacing_m=1.e-6,B_max_nT=1.,mass_range=[0.,4.],temperature_over_J=.01,
               graph_layers=radius_layers(),
               seeds='Only results/ and results_aggressive/ pure loop-area optimizations',
               phase_driven_seeds_allowed=False,global_layout_optimality_proven=False)
    write_json(out/'configuration.json',value)
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['optimize','project','evaluate','manifest'],required=True)
    parser.add_argument('--radii',nargs='+',type=float)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--masses',type=float,nargs='+',default=[0.,2.25,4.])
    parser.add_argument('--fields',type=float,nargs='+',default=[1.])
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    manifest(args.out)
    with threadpool_limits(limits=1):
        for radius in sorted(args.radii or [],reverse=True):
            if args.stage=='evaluate':
                evaluate_radius(radius,args.masses,args.fields,args.out,args.workers)
            else:
                (optimize_radius if args.stage=='optimize' else project_radius)(radius,args.out)
