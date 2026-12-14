"""First boundary covariance sign change for each separately compacted 3D radial ball."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
SCAN = OUT.parent
sys.path.insert(0,str(SCAN/'packed_radius_comparison'))
from compare import LAYOUT, graph, inherited_slots, project, fixed_mass_limit, kernel, pair_value, solve

MASS = 4.


def packed(row):
    radius = float(row['R'])
    c = graph(radius)
    old = inherited_slots(LAYOUT,c['ids'])
    slots = np.empty_like(old)
    for side in (0,1):
        take = c['parity']==side
        occupied,slots[take] = np.unique(old[take],return_inverse=True)
        assert len(occupied)==sum(take)
        np.testing.assert_array_equal(np.argsort(slots[take]),np.argsort(old[take]))
    a,err = project(c,slots)
    boundary = c['rho']>=float(row['rho_cut'])
    assert boundary.sum()==int(row['n_targets'])
    return c,a,err,boundary


def mixed_setup(c,a,boundary):
    edge=np.argmax(abs(a))
    s,t=c['edge_u'][edge],c['edge_v'][edge]
    if not boundary[s]:
        s,t=t,s
    assert boundary[s] and not boundary[t]
    return int(s),int(t)


def mixed_pair_estimate(c,a,boundary,s,t):
    # With s removed the remainder has all positive edge weights. A boundary
    # pair can become negative only if the boundary part of column s does.
    rhs=np.zeros(c['n'])
    rhs[s]=1
    def column(b):
        w=np.cos(b*a)
        assert sum(w<0)<=1
        return solve(kernel(c,w,12.+MASS-c['deg']),rhs)
    b0=np.pi/2/np.max(abs(a))
    step=.0005*b0
    b1=b0+step
    while np.min(column(b1)[boundary])>=-1e-11:
        b1+=step
    i=np.flatnonzero(boundary)[np.argmin(column(b1)[boundary])]
    estimate=brentq(lambda b: column(b)[i], b0,b1,xtol=1e-12)
    return float(estimate),int(i)


def run(row):
    r=float(row['R'])
    c,a,err,boundary=packed(row)
    edge=np.argmax(abs(a))
    s,t=c['edge_u'][edge],c['edge_v'][edge]
    if boundary[s] and boundary[t]:
        rec=fixed_mass_limit(c,a,err,float(row['rho_cut']),mass=MASS)
        lo,hi=rec['positive_through_nT'],rec['negative_by_nT']
        details=rec
    else:
        from mixed_certificate import certify_mixed
        s,t=mixed_setup(c,a,boundary)
        estimate,i=mixed_pair_estimate(c,a,boundary,s,t)
        lo,hi,details=certify_mixed(c,a,err,boundary,s,t,estimate,i)
    # The Hessian at mu=0 and the upper field is a Loewner lower bound for
    # every earlier field and larger mass in the certified interval.
    assert (max(abs(a))+err)*hi<np.pi
    w=np.cos(hi*a)
    stable=pair_value(c,kernel(c,w,12.-c['deg']),w,hi*err+1e-10)['hessian_eigenvalue_lower']
    assert stable>0
    witness=details['witness']
    assert min(witness['rho_i'],witness['rho_j'])>=float(row['rho_cut'])
    assert witness['inverse_upper']<0
    record=dict(radius=r,vertices=c['n'],boundary_sites=int(boundary.sum()),rho_cut=float(row['rho_cut']),
                positive_through_nT=lo,negative_by_nT=hi,witness_mu=MASS,
                i_master=witness['i_master'],j_master=witness['j_master'],
                mass_zero_lambda_lower=float(stable),details=details)
    print(r,lo,hi,flush=True)
    return record


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    rows=list(csv.DictReader((SCAN/'shells.csv').open()))
    if len(sys.argv)>1:
        selected={float(x) for x in sys.argv[1:]}
        rows=[r for r in rows if float(r['R']) in selected]
    with threadpool_limits(1),ProcessPoolExecutor(max_workers=3) as pool:
        for rec in pool.map(run,rows,chunksize=1):
            (OUT/f"R{rec['radius']:.2f}.json").write_text(json.dumps(rec,indent=2,default=lambda x:x.item())+'\n')
