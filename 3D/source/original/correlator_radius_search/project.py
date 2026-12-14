"""Iterative graph projection with a posteriori phase error from the divergence cut bound."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg,LinearOperator
from scipy.constants import h,e

def project(cx,slots):
    p=np.asarray(slots,dtype=np.int64);u,v,n=cx['edge_u'],cx['edge_v'],cx['n']
    x=2*p[u]-int(p[u].max()+p[u].min());y=2*p[v]-int(p[v].max()+p[v].min())
    assert np.max(abs(x))*float(np.max(abs(y))) < 2**48
    q=x*y;A=cx['A'];deg=cx['deg']
    rhs=np.bincount(u,q,minlength=n)-np.bincount(v,q,minlength=n)
    # Null mode is removed with the orthogonal projector onto constants.
    def mv(x):return deg*x-(A@x)+x.mean()
    L=LinearOperator((n,n),matvec=mv);M=LinearOperator((n,n),matvec=lambda x:x/deg)
    z,info=cg(L,rhs,rtol=2e-10,atol=0,M=M,maxiter=7000)
    if info:raise ArithmeticError(f'CG convergence {info}')
    # Iterative refinement drives the divergence to the floating-point floor.
    residual = rhs - mv(z)
    correction, info = cg(L,residual,rtol=1e-6,atol=1e-6,M=M,maxiter=7000)
    if info:raise ArithmeticError(f'CG refinement {info}')
    z += correction
    ap=q-(z[u]-z[v])
    div=np.bincount(u,ap,minlength=n)-np.bincount(v,ap,minlength=n)
    eps=np.finfo(float).eps;edge_error=4*eps*(abs(q)+abs(z[u])+abs(z[v])+1)
    rnorm=np.sum(abs(div))+2*np.sum(edge_error)+32*eps*np.sum(abs(ap))
    factor=2*np.pi*1e-21*(2*e)/h/4
    a=ap*factor
    err=1.00001*(.5*rnorm*factor+edge_error.max()*factor+32*eps*(np.max(abs(a))+1))
    return a,float(err)
