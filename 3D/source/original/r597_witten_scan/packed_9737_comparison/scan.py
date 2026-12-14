"""Compact the attainable ball nearest 10,000 sites; compute the common and fixed-mass field limits."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
SCAN = OUT.parent
PREVIOUS = SCAN/'packed_radius_comparison'
sys.path.insert(0,str(PREVIOUS))
from compare import (MASS, LAYOUT, FieldSolver, fixed_mass_limit, graph, inherited_slots,
                     jackknife_stderr, kernel, pair_value, project, readout, sample_hash)

SMALL, LARGE = 5.10, 5.97
MASSES = np.arange(33)/8
PACKED = OUT/'packed_R5p10_layout.npz'


def prepare():
    shells = pd.read_csv(LAYOUT.with_suffix('.certificate.csv'))
    nearest = shells.loc[(shells.vertices-10000).abs().idxmin()]
    c = graph(SMALL)
    assert nearest.lower < SMALL < nearest.upper and c['n']==nearest.vertices
    old = inherited_slots(LAYOUT,c['ids'])
    packed = np.empty_like(old)
    gaps = []
    for side in (0,1):
        take = c['parity']==side
        positions,packed[take] = np.unique(old[take],return_inverse=True)
        assert len(positions)==sum(take)
        np.testing.assert_array_equal(np.argsort(old[take]),np.argsort(packed[take]))
        gaps.append(int(np.ptp(positions)+1-len(positions)))
    np.savez_compressed(PACKED,endpoint=SMALL,master_ids=c['ids'],slots=packed)
    a,err = project(c,inherited_slots(PACKED,c['ids']))
    probes = readout(c,SMALL)
    zero = pd.read_csv(SCAN/'zero'/f'R{SMALL:.2f}.csv')
    cutoff = zero.rho_cut.iloc[0]
    np.testing.assert_array_equal(np.sort(probes['ids']),np.flatnonzero(c['rho']>=cutoff))
    limits = {str(mu):fixed_mass_limit(c,a,err,cutoff,mass=mu) for mu in [MASS,4.]}

    # At all earlier fields each edge's weight is at least its value at this
    # endpoint (cosine is decreasing). An eigenvalue lower bound at zero mass
    # therefore establishes stability throughout the continuous mass/field box.
    high = limits['4.0']['negative_by_nT']
    assert high*(np.max(abs(a))+err)<np.pi
    w = np.cos(high*a)
    stability = pair_value(c,kernel(c,w,12.-c['deg']),w,high*err+1e-10)
    assert stability['hessian_eigenvalue_lower']>0
    previous = json.loads((PREVIOUS/'devices.json').read_text())
    meta = {
        'small':dict(radius=SMALL,wires=c['n'],radial_shell=[nearest.lower,nearest.upper],
                 next_size=int(shells[shells['lower']==nearest.upper].vertices.iloc[0]),
                 boundary_sites=len(probes['ids']),rho_outer=cutoff,empty_slots_removed=gaps,
                 peak_phase_per_nT=float(max(abs(a))),phase_error=err,limits=limits,
                 min_eigenvalue_lower_at_zero_mass=stability['hessian_eigenvalue_lower']),
        'large':dict(radius=LARGE,**previous[str(LARGE)])}
    (OUT/'devices.json').write_text(json.dumps(meta,indent=2,default=lambda v:v.item()))
    print([(k,r['positive_through_nT'],r['negative_by_nT']) for k,r in limits.items()],flush=True)


def field_grids(meta):
    limits = meta['small']['limits']
    common_end = limits['4.0']['positive_through_nT']
    fixed_end = limits[str(MASS)]['positive_through_nT']
    map_fields = np.unique(np.r_[np.arange(0.,common_end,.25),10.33,10.35,common_end])
    shift_fields = np.unique(np.r_[0.,.05,.075,.10,.15,.20,.30,.45,.60,.8,1.,
                                   1.25,1.5,2.,2.5,3.,4.,5.,6.,7.5,9.,10.,common_end,fixed_end])
    assert map_fields[-1]==common_end and shift_fields[-1]==fixed_end
    return map_fields,shift_fields


def scan_group(task):
    field_chunk,map_fields = task
    with threadpool_limits(1):
        c = graph(SMALL)
        a,_ = project(c,inherited_slots(PACKED,c['ids']))
        p = readout(c,SMALL)
        zero = pd.read_csv(SCAN/'zero'/f'R{SMALL:.2f}.csv')
        for col,key in [('source_sha256','source_ids'),('target_sha256','ids')]:
            assert zero[col].eq(sample_hash(p[key])).all()
        rows = []
        order = None
        for b in field_chunk:
            s = FieldSolver(c,a,p,b,SMALL,block_size=48,predictor_cache_mib=96)
            s.elimination_order = order
            for m in MASSES if b in map_fields else [MASS]:
                row = s.fit(m,return_replicates=(m==MASS))
                assert row['status']=='positive_fit' and row['min_G']>0
                assert row['negative_pairs']==row['zero_pairs']==0
                rows.append(row)
            order = s.elimination_order
            print(f'Completed {b:g} nT',flush=True)
    return rows


def run():
    meta = json.loads((OUT/'devices.json').read_text())
    map_fields, shift_fields = field_grids(meta)
    fields = np.union1d(map_fields,shift_fields)
    with ProcessPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(scan_group,[(fields[i::4],map_fields) for i in range(4)]))
    by_key = {(r['B_nT'],r['mu']):r for batch in batches for r in batch}
    base = by_key[0.,MASS]
    baseline = base['Delta']
    zero_reps = base['source_replicates']
    shift = []
    for b in shift_fields:
        row = by_key[b,MASS].copy()
        reps = row.pop('source_replicates')
        row.update(R_delta=(row['Delta']-baseline)/baseline,
                   R_delta_paired_se=float(jackknife_stderr((reps-zero_reps)/zero_reps)))
        shift.append(row)
    small = pd.DataFrame(shift)
    prev = pd.read_csv(PREVIOUS/'fixed_mass_field_scan.csv')
    large = prev.loc[prev.R==LARGE]
    assert large.B_nT.max()==meta['large']['positive_through_nT']
    pd.concat([small,large],ignore_index=True).to_csv(OUT/'fixed_mass_field_scan.csv',index=False)
    columns = ['R','B_nT','mu','Delta','Delta_jackknife_stderr','n_sources','n_targets',
               'n_pairs','min_G','linear_residual','reciprocity_error']
    grid = pd.DataFrame([by_key[b,m] for b in map_fields for m in MASSES],columns=columns)
    assert len(grid)==len(map_fields)*len(MASSES)
    archive = pd.read_csv(SCAN/'zero'/f'R{SMALL:.2f}.csv').sort_values('mu')
    for col in ['Delta','Delta_jackknife_stderr']:
        np.testing.assert_allclose(grid.loc[grid.B_nT==0,col],archive[col],atol=2e-10,rtol=0)
    grid.to_csv(OUT/'compact_delta_mass_field.csv',index=False)
    print(small[small.B_nT.isin([0,1,shift_fields[-1]])][['B_nT','Delta','R_delta']],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',choices=['prepare','run'])
    args=p.parse_args()
    with threadpool_limits(1):
        (prepare if args.job=='prepare' else run)()
