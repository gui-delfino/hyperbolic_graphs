"""Uniform certificates for entrywise covariance positivity, including signed bonds."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, splu

EPS=np.finfo(float).eps

def project_with_error(n,u,v,slots):
    """Project integer-slot phases. Certify each projected link with a cut-flow bound."""
    u=np.asarray(u);v=np.asarray(v);p=np.asarray(slots,dtype=np.int64)
    # Integer 4*raw in grid units; constants on either wire family are pure gauge.
    x=2*p[u]-int(p[u].max()+p[u].min())
    y=2*p[v]-int(p[v].max()+p[v].min())
    q=x*y
    if np.max(abs(x))*float(np.max(abs(y)))>=2**48: raise ValueError('slot product too large')
    D=sp.csr_matrix((np.tile([1.,-1.],len(u)),(np.repeat(np.arange(len(u)),2),np.column_stack([u,v]).ravel())),shape=(len(u),n))
    # Integer divergence is exact in this problem.
    L=(D.T@D).tocsc(); rhs=D.T@q.astype(float); lu=splu(L[1:,1:],permc_spec='MMD_AT_PLUS_A')
    z=np.zeros(n);z[1:]=lu.solve(rhs[1:])
    for _ in range(2):z[1:]+=lu.solve((rhs-L@z)[1:])
    grad=z[u]-z[v]; ap=q-grad
    div=D.T@ap
    # Certified absolute perturbation of a double in q-(z_u-z_v).
    edge_error=4*EPS*(abs(q)+abs(z[u])+abs(z[v])+1.)
    # Bound the exact residual 1-norm by the computed residual plus rounding.
    # Max 12 terms in a sparse divergence row.
    r_norm=np.sum(abs(div))+2*np.sum(edge_error)+32*EPS*np.sum(abs(ap))
    # Across a potential-level cut, each gradient error points the same way.
    # The magnitude on any link is at most half the l1 divergence residual.
    factor=2*np.pi*1.e-21*(2*1.602176634e-19)/6.62607015e-34/4
    a=ap*factor
    err=1.000001*(.5*r_norm*factor+edge_error.max()*factor+32*EPS*(np.max(abs(a))+1))
    return a,float(err)

def _adj(n,u,v,data):
    return sp.csr_matrix((np.r_[data,data],(np.r_[u,v],np.r_[v,u])),shape=(n,n))

def _certified_cos(x):
    # All arguments used here are small enough to avoid range reduction. The
    # Lagrange remainder to order 45 is at most 8^46/46!. Summing the absolute
    # Taylor terms costs less than cosh(8). A 256-double-epsilon rounding
    # allowance times cosh(8) covers powers, division, summation and endpoints.
    if np.max(np.abs(x))>8.:
        raise ValueError('Need explicit reduction for angles above 8 radians')
    term=np.ones_like(x);value=term.copy();xx=-x*x
    for k in range(1,23):
        term=term*xx/((2*k-1)*(2*k))
        value+=term
    return value

def _lohi_cos(a,ae,lo,hi):
    x=np.maximum(0.,abs(a)-ae)*lo
    y=(abs(a)+ae)*hi
    # Uniformly pad input and transcendental evaluations on this angular range.
    delta=1.e-10
    low=np.minimum(_certified_cos(x),_certified_cos(y))-delta
    up=np.maximum(_certified_cos(x),_certified_cos(y))+delta
    low[np.ceil((x-np.pi)/(2*np.pi)-1.e-13)<=np.floor((y-np.pi)/(2*np.pi)+1.e-13)]=-1.
    up[np.ceil(x/(2*np.pi)-1.e-13)<=np.floor(y/(2*np.pi)+1.e-13)]=1.
    return np.maximum(-1.,low),np.minimum(1.,up)

def check_interval(n,u,v,a,phase_error,b0,b1,max_bad=700,*,max_mass=4.):
    """Rigorous up to the reported projection and elementary-function guard bands."""
    w,whi=_lohi_cos(a,phase_error,b0,b1)
    bad=np.flatnonzero(w<=0)
    record=dict(lo=b0,hi=b1,n_bad=len(bad),weakest_weight_lower=float(w.min()))
    if len(bad)==0:
        return dict(record,passed=True,method='positive_bonds')
    if len(bad)>max_bad:
        return dict(record,passed=False,method='too_many_bad')
    S=np.unique(np.r_[u[bad],v[bad]])
    free=np.ones(n,bool);free[S]=False
    deg=np.bincount(np.r_[u,v],minlength=n)
    A=_adj(n,u,v,w)
    diagonal=12.+max_mass-deg+np.bincount(u,weights=whi,minlength=n)+np.bincount(v,weights=whi,minlength=n)+1.e-12
    admargin=float(np.min(diagonal-np.asarray(np.abs(A).sum(axis=1)).ravel())-1.e-12)
    if admargin<=0:
        return dict(record,passed=False,method='diagonal_dominance')
    # Three-step positive walks through the free set contribute to the effective
    # bond after Schur elimination. Every other omitted such walk is nonnegative.
    margins=[]
    for e in bad:
        s,t=int(u[e]),int(v[e]);start=A.getrow(s);stop=A.getrow(t)
        js=start.indices[free[start.indices]];ks=stop.indices[free[stop.indices]]
        if len(js)==0 or len(ks)==0: compensation=0.
        else:
            sj=start[:,js].toarray().ravel()/diagonal[js]
            kt=stop[:,ks].toarray().ravel()/diagonal[ks]
            compensation=float(sj@(A[js][:,ks]@kt))
        margins.append(float(w[e]+compensation)-2.e-12)
    if min(margins)>0:
        return dict(record,passed=True,method='three_step_schur',min_margin=min(margins))
    if len(S)>180:
        return dict(record,passed=False,method='three_step_inconclusive',min_margin=min(margins))
    # Exact criterion for the comparison matrix. For a connected graph, the
    # sign on the bad-endpoint principal inverse block decides strict positivity.
    Q=sp.diags(diagonal,format='csr')-A
    least=np.inf
    for target in S:
        unit=np.zeros(n);unit[target]=1.
        # Positive diagonal dominance gives an inexpensive local solve and an
        # absolute residual enclosure, independent of the CG stopping test.
        sol,_=cg(Q,unit,rtol=1.e-14,atol=0.,maxiter=500)
        res=np.max(np.abs(unit-Q@sol))
        guard=64*EPS*((diagonal.max()+12)*np.max(abs(sol))+1)
        error=(res+guard)/admargin
        least=min(least,float(np.min(sol[S]-error)))
        if least<=0:break
    return dict(record,passed=least>0,method='bad_endpoint_inverse',min_margin=least)

def certify_field(n,u,v,a,bmax=1.,phase_error=1.e-7,depth=8,*,max_mass=4.):
    """Certify inverse positivity up to max_mass, on the stable branch."""
    result=[]
    def interval(lo,hi,d):
        rec=check_interval(n,u,v,a,phase_error,lo,hi,max_mass=max_mass)
        if rec['passed'] or d==0:
            result.append(rec)
            return rec['passed']
        mid=(lo+hi)/2
        return interval(lo,mid,d-1) and interval(mid,hi,d-1)
    return interval(0.,float(bmax),depth),result

def direct_witness(n,u,v,a,phase_error,b,mu=4.):
    w=_certified_cos(a*b)
    idx=np.argmin(w)
    if w[idx]>=0:return None
    deg=np.bincount(np.r_[u,v],minlength=n)
    diagonal=mu+12-deg+np.bincount(u,weights=w,minlength=n)+np.bincount(v,weights=w,minlength=n)
    K=sp.diags(diagonal,format='csc')-_adj(n,u,v,w).tocsc()
    d=mu+12.-deg+2*(np.bincount(u,weights=np.minimum(0.,w),minlength=n)+np.bincount(v,weights=np.minimum(0.,w),minlength=n))
    margin=float(d.min())-2*deg.max()*(phase_error*b+1.e-10)
    if margin<=0:return None
    lu=splu(K,permc_spec='MMD_AT_PLUS_A')
    for e in np.argsort(w)[:min(10,(w<0).sum())]:
        vec=np.zeros(n);vec[v[e]]=1
        col=lu.solve(vec);col+=lu.solve(vec-K@col)
        res=max(abs(vec-K@col))
        e_inf=(res+64*EPS*(40*max(abs(col))+1)+2*deg.max()*(phase_error*b+1.e-10)*max(abs(col)))/margin
        jj=int(np.argmin(col))
        if col[jj]+e_inf<0:return dict(mu=mu,B=b,i=jj,j=int(v[e]),inverse_value=float(col[jj]),upper_bound=float(col[jj]+e_inf),SDD_margin=margin)
    return None
