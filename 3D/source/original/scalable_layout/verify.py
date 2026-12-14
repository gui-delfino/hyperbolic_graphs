"""Verify a single physical wire-slot file on nested balls, without reordering wires."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import inherited_radius_witten as fit
from inherited_radius_geometry import _shell_probes
from scan_coulomb_radius import load_radius
from strict_loop_radius_scan import radius_layers

@lru_cache(maxsize=32)
def layer(radius):
    cx,_,_,ids=load_radius(radius)
    D=cx['D']
    L=(D.T@D).tocsc()
    return cx,ids,L,splu(L[1:,1:])

def evaluate_geometry(radius,master,slots):
    cx,ids,L,lu=layer(radius)
    sort=np.argsort(master)
    take=sort[np.searchsorted(master[sort],ids)]
    np.testing.assert_array_equal(ids,master[take])
    p=slots[take]
    for g in (cx['rows0'],cx['cols0']):
        assert len(np.unique(p[g]))==len(g)
    D=cx['D']; F=cx['F']; factor=2*np.pi*1e-21/fit.m.PHI0
    # Centering either coordinate is a pure gradient on this bipartite graph.
    raw=factor*(p[cx['edge_u']]-float(p[cx['rows0']].mean()))*(p[cx['edge_v']]-float(p[cx['cols0']].mean()))
    rhs=D.T@raw; shift=np.zeros(cx['n'])
    shift[1:]=lu.solve(rhs[1:]);shift[1:]+=lu.solve((rhs-L@shift)[1:])
    a=raw-D@shift
    area=(p[F[:,1]]-p[F[:,0]])*(p[F[:,3]]-p[F[:,2]])
    flux_err=max(abs(cx['C']@a-factor*area));div_err=max(abs(D.T@a))
    if max(flux_err,div_err)>1e-8:raise ValueError('Projection verification failed')
    return cx,ids,a,dict(R=radius,vertices=len(ids),edges=len(a),faces=len(F),maximum_area_um2=int(np.max(np.abs(area))),rms_area_um2=float(np.sqrt(np.mean(area.astype(float)**2))),max_abs_phase_per_nT=float(np.max(np.abs(a))),rms_phase_per_nT=float(np.sqrt(np.mean(a*a))),mean_stiffness_loss_percent_1nT=float(100*np.mean(1-np.cos(a))),all_positive_bond_field_limit_nT=float(np.pi/(2*np.max(np.abs(a)))),max_divergence=float(div_err),max_stokes_error=float(flux_err))

def run(path,out,radii,fields,masses,geometry):
    with np.load(path) as data:
        master=data['master_ids'];slots=data['slots'];endpoint=float(data['endpoint'])
    if not np.issubdtype(slots.dtype,np.integer):raise ValueError('Integer wire slots required')
    assert len(master)==len(np.unique(master))==len(slots)
    out.mkdir(parents=True,exist_ok=True)
    if geometry:
        shells=[s for s in radius_layers() if s['radius']<=endpoint+1e-9]
        results=[]
        for info in shells:
            r=info['radius']
            _,_,_,entry=evaluate_geometry(r,master,slots)
            entry.update(R_lower=info['graph_radius_lower'],R_upper_exclusive=info['graph_radius_upper_exclusive'])
            results.append(entry)
        fit.write_table(out/'every_layer.csv',results)
        print('Geometry bounds:',len(results),max(q['max_abs_phase_per_nT'] for q in results),min(q['all_positive_bond_field_limit_nT'] for q in results),flush=True)
    for r in radii:
        if r>endpoint+1e-12:raise ValueError('Radius outside layout')
        cx,ids,a,result=evaluate_geometry(r,master,slots)
        probes,stats=_shell_probes(cx); blocks=fit.predictors(cx,probes)
        for field in fields:
            k=fit.m.weighted_kernel(cx,np.cos(field*a),fit.m.pin_weights(cx,0))
            lam,err,_=fit.m.smallest_eigenpair(k)
            if err>1e-7:raise ArithmeticError('Eigenpair verification')
            rows=[]
            for mu in masses:
                row,_=fit.mass_fit(cx,a,probes,blocks,field,mu,lam)
                row.update(n_sources=len(probes['source_ids']),n_targets=len(probes['ids']),boundary_fraction=stats['boundary_fraction'],rho_cut=stats['rho_outer'])
                rows.append(row)
            fit.write_table(out/f'fits_R{r:.3f}_B{field:g}.csv',rows)
            print(r,field,'fits',len(rows),flush=True)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('layout',type=Path);args.add_argument('out',type=Path)
    args.add_argument('--geometry',action='store_true');args.add_argument('--radii',type=float,nargs='*',default=[])
    args.add_argument('--fields',type=float,nargs='+',default=[0.,1.]);args.add_argument('--masses',type=float,nargs='*')
    a=args.parse_args()
    with threadpool_limits(limits=1):
        run(a.layout,a.out,a.radii,a.fields,a.masses if a.masses is not None else np.arange(33)/8,a.geometry)
