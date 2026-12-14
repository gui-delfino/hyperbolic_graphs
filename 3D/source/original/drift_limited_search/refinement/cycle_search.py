"""Optimize physical loop areas for frozen-radius candidates at 1 micrometre pitch.

The objective uses shoelace areas of squares and of fundamental cycles from a
radially decreasing tree. All cycle areas are evaluated directly on wire slots.
The search routine does not use a magnetic field or a gauge projection.
"""
from pathlib import Path
import sys
import argparse
import numpy as np
from scipy import sparse
from numba import njit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'correlator_radius_search')]
from geometry import graph, map_old


def cycles(cx):
    n = cx['n']
    rho, adj = cx['rho'], cx['A']
    parent = np.full(n,-1,np.int64)
    depth = np.zeros(n,np.int64)
    for u in np.argsort(rho)[1:]:
        nbr=adj.indices[adj.indptr[u]:adj.indptr[u+1]]
        q=nbr[np.argmin(rho[nbr])]
        assert rho[q] < rho[u]-1.e-8
        parent[u]=q
        depth[u]=depth[q]+1
    loops=[list(face[[0,2,1,3]]) for face in cx['F']]
    for u,v in zip(cx['edge_u'],cx['edge_v']):
        if parent[u]==v or parent[v]==u:continue
        i,j=u,v;left=[u];right=[v]
        while i!=j:
            if depth[i]>=depth[j]:i=parent[i];left.append(i)
            else:j=parent[j];right.append(j)
        ls=left+right[-2::-1] if len(right)>1 else left
        # The omitted tree meeting vertex already occurs in the left segment.
        assert len(ls)>=4 and len(ls)%2==0 and len(set(ls))==len(ls)
        if len(ls)>4:loops.append(ls)
    loc=[];plus=[];minus=[];cs=[];lens=[]
    for k,loop in enumerate(loops):
        ls=len(loop);lens.append(ls)
        for j,v in enumerate(loop):
            nxt,prev=loop[(j+1)%ls],loop[j-1]
            if cx['parity'][v]:nxt,prev=prev,nxt
            loc.append(v);plus.append(nxt);minus.append(prev);cs.append(k)
    v,ep,em,cycle,lens=map(np.array,[loc,plus,minus,cs,lens])
    order=np.argsort(v,kind='stable')
    ptr=np.r_[0,np.cumsum(np.bincount(v,minlength=n))]
    return v,ep,em,cycle,lens,order,ptr


@njit(cache=True)
def penalty(area, inv_unit, budget):
    magnitude=abs(area)
    excess=max(0.,magnitude-budget)*inv_unit
    raw=magnitude*inv_unit
    return excess*excess + .05*raw*raw + .0015*excess**6


@njit(cache=True)
def epoch(p,row,col,cycle_ptr,verts,near_plus,near_minus,cycle,order,ptr,
          areas,iv,budget,objective,locked,temperature,draws,seed):
    np.random.seed(seed)
    nc=len(areas)
    seen=np.full(nc,-1,np.int64);inc=np.zeros(nc)
    touched=np.empty(nc,np.int64)
    for rep in range(draws):
        k=np.random.randint(nc)
        if np.random.rand()<.75:
            for _ in range(8):
                g=np.random.randint(nc)
                if objective[g]>objective[k]:k=g
        pos=np.random.randint(cycle_ptr[k],cycle_ptr[k+1]);u=verts[pos]
        # Even-index positions in these loops are row vertices throughout.
        wire=row if (pos-cycle_ptr[k])%2==0 else col
        s=p[u]
        if locked[u]: continue
        r=np.random.rand()
        if r<.45: tap=s+np.random.randint(-20,21)
        elif r<.83: tap=s+np.random.randint(-1,2)*int(2+len(wire)**np.random.rand())
        elif r<.94:
            id2=cycle_ptr[k]+2*np.random.randint((cycle_ptr[k+1]-cycle_ptr[k])//2)+(pos-cycle_ptr[k])%2
            tap=p[verts[id2]]+np.random.randint(-12,13)
        else:tap=np.random.randint(len(wire))
        t=min(len(wire)-1,max(0,tap))
        if s==t:continue
        vv=wire[t];num=0
        if locked[vv]: continue
        for node,ds in ((u,t-s),(vv,s-t)):
            for j in range(ptr[node],ptr[node+1]):
                ix=order[j];g=cycle[ix]
                if seen[g]!=rep:
                    seen[g]=rep;inc[g]=0.;touched[num]=g;num+=1
                inc[g]+=ds*(p[near_plus[ix]]-p[near_minus[ix]])
        delta=0.
        for j in range(num):
            g=touched[j];delta+=penalty(areas[g]+inc[g],iv[g],budget[g])-objective[g]
        if delta<=0 or (temperature>0 and np.random.rand()<np.exp(-delta/temperature)):
            p[u]=t;p[vv]=s;wire[t]=u;wire[s]=vv
            for j in range(num):
                g=touched[j];areas[g]+=inc[g];objective[g]=penalty(areas[g],iv[g],budget[g])


def run(radius,seed,epochs,old_scale,new_scale,shrink,initial,out,draws,lock=0.,compress=1.,follow=False,insert=-1.):
    from search import extend, positions
    c=graph(radius);v,ep,em,cy,L,order,ptr=cycles(c);nf=len(c['F'])
    cp=np.r_[0,np.cumsum(L)]
    def areas(p):
        return np.add.reduceat(p[v]*(p[ep]-p[em])*(c['parity'][v]==0),cp[:-1])
    if initial=='old':
        row,col=extend(c,'old',insert,True,3)
    else:
        with np.load(initial) as z:
            same=np.array_equal(z['master_ids'],c['ids'])
            p=z['slots']
        if same:
            row,col=[s[np.argsort(p[s])] for s in (c['rows0'],c['cols0'])]
        else:
            row,col=extend(c,initial,insert,True,3)
    p=positions(c,row,col);ar=areas(p).astype(float)
    idx,ps=map_old(c);old=np.full(c['n'],-1,np.int64);old[idx]=ps
    locked=np.zeros(c['n'],bool)
    if lock:
        core=graph(lock)
        locked[np.searchsorted(c['ids'],core['ids'][core['deg']>1])]=True
        for ax,wire in enumerate((row,col)):
            fix=wire[locked[wire]];fix=fix[np.argsort(old[fix])]
            free=wire[~locked[wire]]
            center=np.median(old[fix])
            desired=np.round((old[fix]-center)*compress + np.median(p[fix])).astype(np.int64)
            # Sorted integer labels need at least one full physical slot apart.
            shifts=np.arange(len(fix));desired=np.maximum.accumulate(desired-shifts)+shifts
            desired+=max(0,-min(desired))-max(0,max(desired)+1-len(wire))
            vac=np.setdiff1d(np.arange(len(wire)),desired,assume_unique=True)
            p[fix]=desired;p[free]=vac
            wire[desired]=fix;wire[vac]=free
    reference=areas(old).astype(float)
    ref=abs(reference)
    ar=areas(p).astype(float)
    radius_at_birth=np.maximum.reduceat(c['rho'][v],cp[:-1])
    inside=radius_at_birth<=5.5+1.e-10
    scale=np.where(inside,old_scale*np.exp(.85*(np.maximum(3.7,radius_at_birth)-5)),new_scale)
    scale*=np.sqrt(np.maximum(1,L/4))
    iv=1/scale
    budgets=np.where(inside,shrink*ref,0.)
    target=np.zeros(len(ar))
    if follow:
        target[inside]=shrink*reference[inside]
        budgets[inside]=.06*ref[inside]
        ar-=target
    objective=np.array([penalty(a,u,b) for a,u,b in zip(ar,iv,budgets)])
    rng=np.random.default_rng(seed);out.mkdir(exist_ok=True,parents=True)
    for e in range(1,epochs+1):
        t=.007*(1.e-4)**(((e-1)%10)/9)
        epoch(p,row,col,cp,v,ep,em,cy,order,ptr,ar,iv,budgets,objective,locked,t,draws,int(rng.integers(2**31-1)))
        if e in (8,20,40,80) or e==epochs:
            np.testing.assert_allclose(ar+target,areas(p),atol=1.e-6,rtol=0.)
            name=out/f'cycle_r{radius:g}_s{seed}_e{e}.npz'
            np.savez_compressed(name,master_ids=c['ids'],slots=p,endpoint=radius,seed=seed,
               epochs=e,old_scale=old_scale,new_scale=new_scale,shrink=shrink,initial=initial,draws=draws,lock=lock,compress=compress,follow=follow,insert=insert)
            print(name.name,round(objective.mean(),5),int(max(abs(ar[:nf]))),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name,t in [('radius',float),('seed',int),('epochs',int),('old_scale',float),('new_scale',float),('shrink',float),('initial',str),('out',Path),('draws',int)]: ap.add_argument(name,type=t)
    ap.add_argument('--lock',type=float,default=0.)
    ap.add_argument('--compress',type=float,default=1.)
    ap.add_argument('--follow',action='store_true')
    ap.add_argument('--insert',type=float,default=-1.)
    with threadpool_limits(1):run(**vars(ap.parse_args()))
