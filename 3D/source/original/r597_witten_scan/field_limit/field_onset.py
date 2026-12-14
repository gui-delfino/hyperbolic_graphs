"""First loss of positivity on the saved R=5.97 wire layout. B is in nT."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from correlator_radius_search.geometry import graph
from correlator_radius_search.project import project
from signed_green_certificate.green import certify_field

LAYOUT = ROOT / 'r520_followup/targeted/wire_s32943_e6_trim5.97.npz'


def save(name, data):
    with (OUT / name).open('w') as f:
        json.dump(data, f, indent=2, default=lambda x: x.item())


def get_graph(radius):
    c = graph(radius)
    with np.load(LAYOUT) as data:
        indices = np.searchsorted(data['master_ids'], c['ids'])
        np.testing.assert_array_equal(data['master_ids'][indices], c['ids'])
        a, err = project(c, data['slots'][indices])
    return c, a, err


def kernel(c, w, pins):
    n, u, v = c['n'], c['edge_u'], c['edge_v']
    d = pins + np.bincount(u,w,minlength=n) + np.bincount(v,w,minlength=n)
    adj = sparse.csr_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n,n))
    return sparse.diags(d,format='csr')-adj


def solve(k, rhs):
    x,info = cg(k,rhs,rtol=5e-15,atol=0.,maxiter=1200)
    if info:
        raise ArithmeticError(info)
    return x


def pair_value(c, k, w, weight_error=0., pin_error=0.):
    """Whole source column through the weakest edge, and an infinity-norm enclosure."""
    edge = int(np.argmin(w))
    u, v = c['edge_u'][edge], c['edge_v'][edge]
    rhs = np.zeros(c['n'])
    rhs[v] = 1.
    x = solve(k,rhs)
    # For positive columns the global minimum can be extremely close to zero.
    i = int(np.argmin(x)) if x.min() < -1e-14 else int(u)
    # A scaled Gershgorin bound also works at mu=0. With q>0, define
    # H=diag(K)-|offdiag(K)|. Hq>=1 bounds the inverse infinity norm.
    H = 2*sparse.diags(k.diagonal(),format='csr')-abs(k)
    q = solve(H, np.ones(c['n']))
    delta = 2*c['deg'].max()*weight_error + pin_error
    lower = (H @ q).min() - (delta+5e-12)*max(abs(q))
    assert lower > 0 and q.min()>0
    inverse_norm = max(q)/lower
    residual = max(abs(rhs-k@x)) + 2e-13*(1+64*max(abs(x)))
    error = inverse_norm*(residual+delta*max(abs(x)))
    def pair(j):
        return dict(i_master=int(c['ids'][j]), j_master=int(c['ids'][v]),
                    rho_i=float(c['rho'][j]), rho_j=float(c['rho'][v]),
                    inverse_value=float(x[j]), inverse_upper=float(x[j]+error))
    return dict(pair=pair(i),weak_edge=pair(u),negative_bonds=int(sum(w<0)),
                inverse_error=float(error),min_weight=float(w[edge]),
                hessian_eigenvalue_lower=float(1/inverse_norm))


def point_fixed(c,a,err,b):
    w = np.cos(b*a)
    return pair_value(c,kernel(c,w,16.-c['deg']),w,b*err+1e-10)


def historic_shells():
    with LAYOUT.with_suffix('.certificate.csv').open() as f:
        return list(csv.DictReader(f))


def fixed_radius(row):
    c, a, err = get_graph(float(row['evaluated']))
    bond_zero = np.pi/2/max(abs(a))
    def value(b):
        return point_fixed(c,a,err,b)['pair']['inverse_value']
    lo,hi = bond_zero,bond_zero+.003
    while value(hi)>=0:
        hi += .003
    for _ in range(13):
        mid = (lo+hi)/2
        if value(mid)<0: hi=mid
        else: lo=mid
    # Round outwards, leaving room for certified phase/linear-solve error.
    safe = (np.floor(lo*1e5)-1)/1e5
    failed = (np.ceil(hi*1e5)+1)/1e5
    u,v,n = c['edge_u'],c['edge_v'],c['n']
    for _ in range(100):
        ok,detail = certify_field(n,u,v,a,bmax=safe,phase_error=err,depth=12)
        if ok: break
        safe=round(safe-.00001,5)
    assert ok,(row,safe,detail)
    witness=point_fixed(c,a,err,failed)
    assert witness['pair']['inverse_upper']<0
    # Establish stability even at mass zero. Since cos(Ba) decreases over
    # this range, the endpoint is a Loewner lower bound for all earlier B.
    w=np.cos(failed*a)
    eig=pair_value(c,kernel(c,w,12.-c['deg']),w,failed*err+1e-10)['hessian_eigenvalue_lower']
    result=dict(radius_range=[float(row['lower']),float(row['upper'])],
                vertices=n,bond_zero_nT=bond_zero,all_positive_through_nT=safe,
                negative_by_nT=failed,mass_at_witness=4.,witness=witness,
                mass_zero_eigenvalue_lower=eig,phase_error=err,certificate=detail)
    print('fixed',row['lower'],safe,failed,witness['pair'],flush=True)
    save('fixed_'+row['lower']+'.json',result)


def relax(c, a, pins, start):
    D=c['D']
    x=start.copy()
    for _ in range(15):
        q=D@x-a
        g=D.T@np.sin(q)+pins*np.sin(x)
        w=np.cos(q)
        k=kernel(c,w,pins*np.cos(x))
        norm=max(abs(g))
        if norm<1e-12:
            return x,k,w,float(norm)
        step=solve(k,g)
        assert max(abs(step))<.5
        x-=step
    raise ArithmeticError('Local equilibrium did not converge')


def enclosed_local_pair(c, k, w, grad, pins, phase_error):
    # A contraction around the computed equilibrium encloses the effect of
    # both the Coulomb phase error and the stationary-equation residual.
    raw=pair_value(c,k,w)
    invnorm=1/raw['hessian_eigenvalue_lower']
    radius=2*invnorm*(grad+c['deg'].max()*phase_error+1e-11)
    delta=2*c['deg'].max()*(phase_error+2*radius)+pins.max()*radius+5e-12
    assert invnorm*delta < .49
    return pair_value(c,k,w,phase_error+2*radius,radius*pins.max()),radius


def local_points(mass):
    c,a,err=get_graph(5.97)
    pins=12.-c['deg']+mass
    phi=np.zeros(c['n'])
    out=[]
    for b in (.25,.5,.75,.92,.95,.97,.98,.99,1.,1.01,1.025,1.05):
        phi,k,w,grad=relax(c,b*a,pins,phi)
        if b<.92: continue
        phase_err=b*err+1e-10
        result,radius=enclosed_local_pair(c,k,w,grad,pins,phase_err)
        out.append(dict(B_nT=b,mu=mass,gradient_inf=grad,phi_sup_error=radius,
                        all_weights_positive=bool(np.min(w)>phase_err+2*radius),
                        **result))
        print('relaxed',mass,b,result['negative_bonds'],result['pair'],flush=True)
    save(f'relaxed_mass{mass:g}.json',out)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('mode',choices=['fixed','local'])
    arg.add_argument('val',type=float)
    args=arg.parse_args()
    with threadpool_limits(1):
        if args.mode=='fixed':
            rows=historic_shells()
            fixed_radius(next(r for r in rows if float(r['lower'])<=args.val<=float(r['upper'])))
        else: local_points(args.val)
