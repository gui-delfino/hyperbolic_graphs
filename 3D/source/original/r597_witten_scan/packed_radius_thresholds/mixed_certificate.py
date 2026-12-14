"""Certify boundary signs when the sole potentially negative edge joins the shell to its interior."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from signed_green_certificate.green import _adj, _lohi_cos
from field_onset import kernel, solve


def certify_mixed(c,a,err,boundary,s,t,estimate,i):
    u,v,n=c['edge_u'],c['edge_v'],c['n']
    keep=np.arange(n)!=s
    local=np.full(n,-1,dtype=int)
    local[keep]=np.arange(n-1)
    neighbors=c['A'][t].indices
    interface=neighbors[neighbors!=s]
    assert boundary[s] and not boundary[t] and i in interface and boundary[i]
    assert connected_components(c['A'],directed=False,return_labels=False)==1
    peak=max(abs(a))
    bond_safe=(np.pi/2-1.e-8)/(peak+err)
    assert _lohi_cos(a,err,0.,bond_safe)[0].min()>0
    safe=float(np.floor(estimate*1.e5-2)/1.e5)
    fail=float(np.ceil(estimate*1.e5+2)/1.e5)
    nonincident=(u!=s)&(v!=s)
    assert min(_lohi_cos(a,err,0,fail)[0][nonincident])>0

    def bounds(b0,b1,m0,m1,upper=False):
        # Q=K without row/column s is an M-matrix. The normalized source
        # column on the remainder is y=G[:,s]/G[s,s]=Q^-1 p, p=-K[:,s].
        low,high=_lohi_cos(a,err,b0,b1)
        bad=np.flatnonzero(low<=0)
        assert all({int(u[k]),int(v[k])}=={s,t} for k in bad)
        a_lo=_adj(n,u,v,low)
        a_hi=_adj(n,u,v,high)
        sum_lo=np.bincount(u,low,minlength=n)+np.bincount(v,low,minlength=n)
        sum_hi=np.bincount(u,high,minlength=n)+np.bincount(v,high,minlength=n)
        diag_lo=12.-c['deg']+m0+sum_lo-2.e-12
        diag_hi=12.-c['deg']+m1+sum_hi+2.e-12
        q_lo=(sparse.diags(diag_lo,format='csr')-a_hi)[keep][:,keep]
        q_hi=(sparse.diags(diag_hi,format='csr')-a_lo)[keep][:,keep]
        h=solve(q_lo,np.ones(n-1))
        den=np.min(q_lo@h)-2e-12*(1+40*np.max(abs(h)))
        assert den>0 and h.min()>0
        norm_bound=max(h)/den
        # Qlo^-1 >= Q^-1 >= Qhi^-1 >= 0 entrywise. The same inverse
        # infinity norm bound encloses the two auxiliary solve residuals.
        if upper:
            p=a_hi.getrow(s).toarray().ravel()[keep]
            q_pos,q_neg=q_lo,q_hi
        else:
            p=a_lo.getrow(s).toarray().ravel()[keep]
            q_pos,q_neg=q_hi,q_lo
        p_pos=np.maximum(p,0.); p_neg=np.maximum(-p,0.)
        x=solve(q_pos,p_pos); z=solve(q_neg,p_neg)
        error=norm_bound*(max(abs(q_pos@x-p_pos))+max(abs(q_neg@z-p_neg))
                          +4.e-12*(1+40*(max(abs(x))+max(abs(z)))))
        return x-z+(error if upper else -error),diag_hi[s]

    boxes=[]
    def cover(b0,b1,m0,m1,depth=0):
        lower,_=bounds(b0,b1,m0,m1)
        margin=float(min(lower[local[interface]]))
        if margin>0:
            boxes.append(dict(B=[b0,b1],mu=[m0,m1],interface_lower=margin))
            return
        if depth>34:raise ArithmeticError((b0,b1,m0,m1,margin))
        if 6*peak*(b1-b0)>m1-m0:
            mid=(b0+b1)/2
            cover(b0,mid,m0,m1,depth+1);cover(mid,b1,m0,m1,depth+1)
        else:
            mid=(m0+m1)/2
            cover(b0,b1,m0,mid,depth+1);cover(b0,b1,mid,m1,depth+1)
    cover(bond_safe,safe,0.,4.)
    # Except at t all entries of p are nonnegative. If y is positive on the
    # neighbors of t, the maximum principle gives positivity outside {s,t}.
    # Every boundary pair follows from G_ij=(Q^-1)_ij+G_is G_sj/G_ss.
    upper,cap=bounds(fail,fail,4.,4.,upper=True)
    assert upper[local[i]]<0
    # SPD gives Gss >= 1/Kss >= 1/cap. Apply it to this negative upper bound.
    strict_upper=float(upper[local[i]]/cap)
    rhs=np.zeros(n);rhs[s]=1.
    numerical=solve(kernel(c,np.cos(fail*a),16.-c['deg']),rhs)[i]
    assert numerical<=strict_upper<0
    return safe,fail,dict(boundary_pair_root_nT=estimate,positive_bonds_through_nT=bond_safe,
        interior_site_master=int(c['ids'][t]),interface_master=c['ids'][interface].tolist(),
        boxes=boxes,witness=dict(i_master=int(c['ids'][i]),j_master=int(c['ids'][s]),
        rho_i=float(c['rho'][i]),rho_j=float(c['rho'][s]),inverse_value=float(numerical),
        inverse_upper=strict_upper))
