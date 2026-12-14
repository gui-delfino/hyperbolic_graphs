"""Two frozen 3D devices at 1 µm pitch. Run prepare, then scan R worker."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
SCAN=OUT.parent
ROOT=SCAN.parent
sys.path[:0]=[str(ROOT),str(ROOT/'scalable_layout'),str(SCAN),str(SCAN/'field_limit')]
from field_scan import LAYOUT, graph, inherited_slots, project, readout, sample_hash
from field_onset import kernel, solve, pair_value
from signed_green_certificate.green import certify_field
from scalable_layout.r606_solver import FieldSolver
from compute_three_magnetic_figures import jackknife_stderr

MASS=2.25
RADII=(5.,5.97)
PACKED=OUT/'packed_R5_wire_layout.npz'


def get_case(r):
    c=graph(r)
    path=PACKED if r==5. else LAYOUT
    a,err=project(c,inherited_slots(path,c['ids']))
    return c,a,err


def fixed_mass_limit(c,a,err,rho_cut,mass=MASS):
    u,v,n=c['edge_u'],c['edge_v'],c['n']
    e=int(np.argmax(abs(a)))
    rhs=np.zeros(n)
    rhs[v[e]]=1.
    pins=12.-c['deg']+mass
    def entry(b):
        return float(solve(kernel(c,np.cos(b*a),pins),rhs)[u[e]])
    bond=np.pi/2/max(abs(a))
    hi=bond
    while entry(hi)>0:
        hi+=.005*bond
    root=brentq(entry,bond,hi)
    # Directly enclose the all-pair positive side and one negative boundary entry.
    safe=np.floor(root*1e5-2)/1e5
    fail=np.ceil(root*1e5+2)/1e5
    ok,proof=certify_field(n,u,v,a,bmax=safe,phase_error=err,depth=14,max_mass=mass)
    assert ok,proof
    w=np.cos(fail*a)
    assert fail*(max(abs(a))+err)<np.pi
    lower_w=np.minimum(0.,w-fail*err-1e-10)
    gersh=pins+2*(np.bincount(u,weights=lower_w,minlength=n)+np.bincount(v,weights=lower_w,minlength=n))
    assert min(gersh)>0
    witness=pair_value(c,kernel(c,w,pins),w,fail*err+1e-10)['weak_edge']
    assert witness['inverse_upper']<0 and min(witness['rho_i'],witness['rho_j'])>rho_cut
    return dict(positive_through_nT=safe,negative_by_nT=fail,boundary_pair_root_nT=root,
                stable_eigenvalue_lower_through_interval=min(gersh),witness=witness,proof=proof)


def prepare():
    metadata={}
    for r in RADII:
        c=graph(r)
        old=inherited_slots(LAYOUT,c['ids'])
        compact=old.copy()
        removed=[]
        for side in (0,1):
            mask=c['parity']==side
            occupied,rank=np.unique(old[mask],return_inverse=True)
            assert len(occupied)==sum(mask)
            compact[mask]=rank
            np.testing.assert_array_equal(np.argsort(old[mask]),np.argsort(rank))
            removed.append(int(np.ptp(occupied)+1-len(occupied)))
        if r==5.:
            np.savez_compressed(PACKED,endpoint=r,master_ids=c['ids'],slots=compact)
        else:
            np.testing.assert_array_equal(old,compact)
        c,a,err=get_case(r)
        with (SCAN/'shells.csv').open() as f:
            shell=next(s for s in csv.DictReader(f) if float(s['R'])==r)
        limit=fixed_mass_limit(c,a,err,float(shell['rho_cut']))
        metadata[str(r)]=dict(wires=c['n'],empty_slots_removed=removed,
            boundary_sites=int(shell['n_targets']),rho_outer=float(shell['rho_cut']),
            phase_absmax_per_nT=max(abs(a)),phase_error=err,fixed_mass=MASS,**limit)
        print(r,'positive through',limit['positive_through_nT'],'negative by',limit['negative_by_nT'],flush=True)
    (OUT/'devices.json').write_text(json.dumps(metadata,indent=2,default=lambda x:x.item()))


def fields(r,safe):
    common=[.05,.075,.1,.15,.2,.3,.45,.6,.8,1.]
    extra=[1.02] if r==5.97 else [1.25,1.5,2,2.5,3,4,5,6,7.5,9,10.5,11.5,12.2]
    return [0.]+common+extra+[safe]


def scan(r,worker):
    c,a,_=get_case(r)
    p=readout(c,r)
    folder=OUT/'parts'
    folder.mkdir(exist_ok=True)
    with (SCAN/'zero'/f'R{r:.2f}.csv').open() as f:
        archive=next(row for row in csv.DictReader(f) if float(row['mu'])==MASS)
    for name,ids in [('source_sha256','source_ids'),('target_sha256','ids')]:
        assert sample_hash(p[ids])==archive[name]
    safe=json.loads((OUT/'devices.json').read_text())[str(r)]['positive_through_nT']
    bs=fields(r,safe)
    order=None
    for b in [0.]+bs[1:][worker::2]:
        solver=FieldSolver(c,a,p,b,r,block_size=48,predictor_cache_mib=0)
        solver.elimination_order=order
        row=solver.fit(MASS,return_replicates=True)
        assert row['status']=='positive_fit' and row['negative_pairs']==row['zero_pairs']==0
        value=row['Delta']
        reps=row.pop('source_replicates')
        order=solver.elimination_order
        if b==0:
            baseline=value
            zero_reps=reps
            assert abs(value-float(archive['Delta']))<1e-9
            assert abs(row['Delta_jackknife_stderr']-float(archive['Delta_jackknife_stderr']))<1e-9
            if worker: continue
        if b==1 and r==5.97:
            with (SCAN/'field'/'R5.97.csv').open() as f:
                old=next(x for x in csv.DictReader(f) if float(x['mu'])==MASS)
            assert abs(value-float(old['Delta']))<1e-9
        row.update(R_delta=(value-baseline)/baseline,
                   R_delta_paired_se=float(jackknife_stderr((reps-zero_reps)/zero_reps)))
        (folder/f'R{r:.2f}_B{b:.5f}.json').write_text(json.dumps(row,default=lambda x:x.item()))
        print(r,b,row['R_delta'],row['R_delta_paired_se'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',choices=['prepare','scan'])
    p.add_argument('radius',nargs='?',type=float,choices=RADII)
    p.add_argument('worker',nargs='?',type=int,choices=(0,1))
    args=p.parse_args()
    with threadpool_limits(1):
        if args.job=='prepare': prepare()
        else: scan(args.radius,args.worker)
