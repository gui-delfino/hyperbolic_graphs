"""Validated interval bounds for the signed Gaussian precision."""

import numpy as np
from scipy import sparse, linalg
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

ROUND=128*np.finfo(float).eps


def cosine(x):
    # For |x|<1.7, alternating Taylor through degree 24, truncation < 3e-21.
    # The bound in weights() additionally covers floating products and the 12
    # recurrences/summations (sum of absolute Taylor terms < cosh(1.7)<3).
    x2=x*x; term=np.ones_like(x); y=term.copy()
    for k in range(1,13):
        term*= -x2/((2*k-1)*(2*k));y+=term
    return y


def weights(a,phase_err,lo,hi):
    assert 0<=lo<=hi and hi*(abs(a).max()+phase_err)<1.7
    slack=hi*phase_err+2e-13
    return cosine(hi*a)-slack,cosine(lo*a)+slack


def adjacency(n,u,v,w):
    return sparse.csr_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n,n))


def rowsum(n,u,v,w):
    return np.bincount(u,w,minlength=n)+np.bincount(v,w,minlength=n)


def h_margin(M,h):
    # Each sparse product row contains at most six nonzero terms.
    return M@h - ROUND*(abs(M)@abs(h)+1)


def global_comparison(e,a,err,pin,mu,upper,*,start):
    wlo,whi=weights(a,err,start,upper);u,v=e.T;n=len(pin)
    diag=pin+mu+rowsum(n,u,v,wlo)-1e-12
    M=sparse.diags(diag)-adjacency(n,u,v,np.maximum(abs(wlo),abs(whi)))
    M=M.tocsr();h=splu(M.tocsc(),permc_spec='MMD_AT_PLUS_A').solve(np.ones(n))
    margin=h_margin(M,h)
    assert h.min()>0 and margin.min()>0
    return h,margin,float(np.min(margin/h)-1e-12)


class Patch:
    def __init__(self,sites,e,a,pin,mu,bd,graph):
        n=len(pin);u,v=e.T
        remap=np.full(n,-1,dtype=np.int32);remap[sites]=np.arange(len(sites))
        incident=(remap[u]>=0)|(remap[v]>=0)
        if len(sites)>80: raise MemoryError("Local block larger than 80 vertices")
        self.u,self.v=remap[u[incident]],remap[v[incident]]
        self.phase=a[incident];self.pin=pin[sites]+mu
        inside=(self.u>=0)&(self.v>=0)
        self.internal=inside
        self.adj_u=self.u[inside];self.adj_v=self.v[inside]
        ports=bd[sites] | (graph[sites][:,sites].getnnz(axis=1)<graph.getnnz(axis=1)[sites])
        self.ports=np.flatnonzero(ports)
        self.rhs=np.eye(len(sites))[:,self.ports]
        self.size=len(sites)

    def diag_sum(self,val):
        u,v=self.u,self.v;n=self.size
        return np.bincount(u[u>=0],val[u>=0],minlength=n)+np.bincount(v[v>=0],val[v>=0],minlength=n)

    def check(self,err,lo,hi,mass_offset=0.,mass_halfwidth=0.):
        l,h=weights(self.phase,err,lo,hi);n=self.size
        mid=(l+h)*.5; rad=(h-l)*.5+1e-14
        def adj(val):
            return adjacency(n,self.adj_u,self.adj_v,val[self.internal])
        dc=self.pin+mass_offset+self.diag_sum(mid)
        K=(sparse.diags(dc)-adj(mid)).tocsr()
        E=(sparse.diags(self.diag_sum(rad)+mass_halfwidth+1e-13)+adj(rad)).tocsr()
        M=(sparse.diags(self.pin+mass_offset-mass_halfwidth+self.diag_sum(l)-1e-12)-adj(np.maximum(-l,h))).tocsr()
        # Midpoint inverse proposal; validate the residual against every K in the interval.
        X=linalg.solve(K.toarray(),self.rhs,assume_a='sym',check_finite=False)
        g=abs(self.rhs-K@X)+E@abs(X)+ROUND*(abs(K)@abs(X)+self.rhs+E@abs(X))
        g=g*(1+ROUND)+1e-300
        Z=linalg.solve(M.toarray(),np.column_stack((g,np.ones(n))),assume_a='sym',check_finite=False)
        htest=Z[:,-1];Z=Z[:,:-1]
        gamma=h_margin(M,htest).min()
        assert htest.min()>0 and gamma>0
        rem=(abs(g-M@Z)+ROUND*(abs(M)@abs(Z)+g)).max(axis=0)*(1+ROUND)+1e-300
        envelope=(abs(Z)+htest[:,None]*(rem/gamma))*(1+ROUND)+1e-300
        return bool(np.all(X[self.ports]>envelope[self.ports]))


def patches(e,a,err,pin,mu,bd,graph,upper,depth,*,start):
    low,_=weights(a,err,start,upper)
    bad=np.flatnonzero(low<=0)
    crit=bad[np.argmax(abs(a[bad]))]
    def dilate(indices,steps):
        mask=np.zeros(len(pin),bool);mask[indices]=True
        for _ in range(steps):
            mask |= (graph@mask.astype(np.int8))>0
        return mask
    mask=dilate(e[bad].ravel(),min(depth,3))|dilate(e[crit],depth)
    ids=np.flatnonzero(mask)
    nc,lab=connected_components(graph[ids][:,ids])
    return [Patch(ids[lab==j],e,a,pin,mu,bd,graph) for j in range(nc)]


def precision(edges,weights,pin,mu):
    n=len(pin); u,v=edges.T
    diagonal=pin+mu+np.bincount(u,weights,minlength=n)+np.bincount(v,weights,minlength=n)
    return sparse.csc_matrix((np.r_[diagonal,-weights,-weights],
        (np.r_[np.arange(n),u,v],np.r_[np.arange(n),v,u])),shape=(n,n))
