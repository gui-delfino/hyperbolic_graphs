"""Grow a new fixed layout; subsequent field checks only read its slots."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
from geometry import graph, map_old, ROOT, HERE
from wire_layout import PHI0, positions
from scalable_layer_search.optimize import sweeps
from strict_loop_radius_scan import add_face_incidence

def extend(cx, initial_file, exponent, renew_leaves=False, harmonic_passes=0):
    if initial_file=='old':
        idx,core_slots=map_old(cx)
    else:
        with np.load(initial_file) as data:
            idx=np.searchsorted(cx['ids'],data['master_ids']);core_slots=data['slots']
            np.testing.assert_array_equal(cx['ids'][idx],data['master_ids'])
    if renew_leaves:
        # Old leaves carry no enclosed flux. When growth closes a loop through
        # one, infer its coordinate from the new face neighbours rather than
        # anchoring it at its arbitrary former storage slot at the end.
        old_adjacency=cx['A'][idx][:,idx]
        keep=np.diff(old_adjacency.indptr)>1
        idx=idx[keep];core_slots=core_slots[keep]
    inner=np.zeros(cx['n'],bool);inner[idx]=True
    p=np.zeros(len(inner));p[idx]=core_slots
    F=cx['F']; side=cx['parity']; innerF=F[np.all(inner[F],axis=1)]
    i,j=np.r_[F[:,0],F[:,2]],np.r_[F[:,1],F[:,3]]
    A=sparse.coo_matrix((np.ones(len(i)),(i,j)),shape=cx['A'].shape).tocsr();A=A+A.T
    deg=np.array(A.sum(1)).ravel()
    free=np.flatnonzero(~inner&(deg>0))
    p[free]=splu((sparse.diags(deg[free]+1.e-9)-A[free][:,free]).tocsc()).solve(A[free][:,idx]@core_slots)
    for iteration in range(harmonic_passes):
        for ax in (0,1):
            l,r=F[:,2*ax:2*ax+2].T
            t,u=F[:,2*(1-ax):2*(1-ax)+2].T
            # For fixed positions on the other wire family the squared face
            # area is exactly the weighted diagonal-graph Dirichlet energy.
            conduct=np.maximum(1.,(p[t]-p[u])**2)
            adj=sparse.coo_matrix((conduct,(l,r)),shape=A.shape).tocsr();adj=adj+adj.T
            free_ax=free[side[free]==ax];anchor=idx[side[idx]==ax]
            d=np.asarray(adj.sum(1)).ravel()[free_ax];prior=1.e-7*np.median(d)
            H=(sparse.diags(d+prior)-adj[free_ax][:,free_ax]).tocsc()
            p[free_ax]=splu(H).solve(adj[free_ax][:,anchor]@p[anchor]+prior*p[free_ax])
    orders=[]
    for ax in (0,1):
        active=(side==ax)&(cx['deg']>1)
        inside=np.flatnonzero(active&inner);inside=inside[np.argsort(p[inside],kind='stable')]
        outside=np.flatnonzero(active&~inner);outside=outside[np.argsort(p[outside],kind='stable')]
        if exponent<0:
            outer_keys=np.mean(p[inside])+(-exponent)*(p[outside]-np.mean(p[inside]))
            sortkey=np.r_[p[inside],outer_keys]
            active_order=np.r_[inside,outside][np.argsort(sortkey,kind='stable')]
            orders.append(np.r_[active_order,np.flatnonzero((side==ax)&(cx['deg']==1))])
            continue
        ranks=np.zeros(cx['n'],int);ranks[inside]=np.arange(len(inside))
        q,r=ranks[innerF[:,2*ax:2*ax+2]].T;t,u=p[innerF[:,2*(1-ax):2*(1-ax)+2]].T
        l,h=np.minimum(q,r),np.maximum(q,r)
        weight=3**(2*(5-np.minimum(5,cx['rho'][innerF].max(1))))
        marginal=(2*(h-l)+1)*(t-u)**2*weight
        load=np.cumsum(np.bincount(l,marginal,minlength=len(inside))-np.bincount(h,marginal,minlength=len(inside)))
        load=np.r_[load[0],load[:-1],load[-2]];med=np.median(load)
        w=(np.maximum(.2*med,load)/med)**(-exponent); cut=np.cumsum(w)/np.sum(w)
        gap=np.searchsorted(cut,(np.arange(len(outside))+.5)/len(outside))
        key=np.r_[np.arange(len(inside)),gap-.4]
        active_order=np.r_[inside,outside][np.argsort(key,kind='stable')]
        orders.append(np.r_[active_order,np.flatnonzero((side==ax)&(cx['deg']==1))])
    return orders

def optimize(r, initial, exponent, coreweight, sweeps_count, seed, scale0, slope, renew_leaves=False,harmonic_passes=0):
    cx=graph(r)
    orders=extend(cx,initial,exponent,renew_leaves,harmonic_passes)
    slots=positions(cx,*orders)
    F=cx['F'];birth=cx['rho'][F].max(1);scale=scale0*np.exp(slope*np.maximum(0,birth-5))
    scale*=coreweight**(-np.clip(5-birth,0,2))
    w=(4.e4/scale)**2
    rng=np.random.default_rng(seed);add_face_incidence(cx)
    fn=HERE/f'candidate_R{r:g}_s{seed}.npz'
    for epoch in range(sweeps_count):
        temperature=.02*(.000001/.02)**((epoch%16)/15)*(.6**(epoch//16))
        sweeps(*orders,slots,F,cx['vf_ptr'],cx['vf_ids'],w,3*scale,temperature,600000,int(rng.integers(2**31-1)))
    np.savez_compressed(fn, slots=slots,master_ids=cx['ids'],endpoint=r,seed=seed,coreweight=coreweight,exponent=exponent,initial=initial,sweeps=sweeps_count,scale=scale0,slope=slope,renew_leaves=renew_leaves,harmonic_passes=harmonic_passes)
    print(fn,flush=True)
    return fn

def phase(cx, slots):
    u,v,D=cx['edge_u'],cx['edge_v'],cx['D'];fac=2*np.pi*1.e-21/PHI0
    raw=-.5*fac*(slots[u]-slots[v]).astype(float)**2
    L=(D.T@D).tocsc();lu=splu(L[1:,1:],permc_spec='MMD_AT_PLUS_A')
    shift=np.zeros(cx['n']);rhs=D.T@raw
    shift[1:]=lu.solve(rhs[1:]);shift[1:]+=lu.solve((rhs-L@shift)[1:])
    a=raw-D@shift
    F=cx['F'];area=(slots[F[:,1]]-slots[F[:,0]])*(slots[F[:,3]]-slots[F[:,2]])
    E=sparse.csr_matrix((np.arange(len(u))+1,(u,v)),shape=cx['A'].shape)
    edges=np.column_stack([np.asarray(E[F[:,i],F[:,j]]).ravel()-1 for i,j in [(0,2),(0,3),(1,3),(1,2)]])
    assert edges.min()>=0
    assert np.abs(a[edges]@np.array([1.,-1.,1.,-1.])-fac*area).max()<1e-8
    assert np.abs(D.T@a).max()<1e-8
    return a

def radius_grid(r):
    with np.load(HERE/'geometry_R6p22.npz') as z:rho=np.arccosh(z['X'][:,0])
    levels=np.unique(np.round(rho,9))
    selected=levels[(levels>5)&(levels<=r)]; return np.r_[5.,np.minimum(r,selected+2.e-8)]

def evaluate(path,all_layers=False):
    with np.load(path) as z: ids=z['master_ids']; slots=z['slots'];r=float(z['endpoint'])
    radii=radius_grid(r) if all_layers else [5,5.5,r]
    records=[]
    for rr in radii:
        cx=graph(rr);ix=np.searchsorted(ids,cx['ids']);assert np.array_equal(ids[ix],cx['ids'])
        from project import project
        a,_=project(cx,slots[ix]);p=max(abs(a));negative=int((np.cos(a)<0).sum())
        rec=dict(radius=rr,vertices=cx['n'],edges=len(a),peak_phase=float(p),rms=np.sqrt(np.mean(a*a)),negative_edges=negative,B_bond=np.pi/(2*p))
        records.append(rec)
        if not all_layers:print(rec,flush=True)
    if all_layers:
        with Path(path).with_suffix('.layers.csv').open('w') as h:
            writer=csv.DictWriter(h,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
        print('layers',len(records),'pmax',max(x['peak_phase'] for x in records),'last',records[-1],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--r',type=float,default=5.8);ap.add_argument('--initial',default='old');ap.add_argument('--sweeps',type=int,default=80)
    ap.add_argument('--exponent',type=float,default=.65);ap.add_argument('--coreweight',type=float,default=3);ap.add_argument('--seed',type=int,default=1401)
    ap.add_argument('--scale',type=float,default=60000);ap.add_argument('--slope',type=float,default=2.5)
    ap.add_argument('--layout',default='');ap.add_argument('--all',action='store_true');ap.add_argument('--renew-leaves',action='store_true');ap.add_argument('--harmonic-passes',type=int,default=0)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        fn=args.layout or optimize(args.r,args.initial,args.exponent,args.coreweight,args.sweeps,args.seed,args.scale,args.slope,args.renew_leaves,args.harmonic_passes)
        evaluate(fn,args.all)
