"""Cache a validated larger hyperbolic ball, then take induced radial subgraphs."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

def generate():
    from honeycomb import honeycomb_ball, build_complex

    ball = honeycomb_ball(6.22)
    cx = build_complex(ball)
    np.savez_compressed(HERE/'geometry_R6p22.npz', X=cx['X'], parity=cx['parity'], F=cx['F'],
                        edge_u=cx['edge_u'],edge_v=cx['edge_v'])
    print('saved', len(cx['X']), len(cx['F']),flush=True)

@lru_cache(maxsize=1)
def master():
    with np.load(HERE/'geometry_R6p22.npz') as saved:
        return {key:saved[key] for key in saved.files}

def graph(radius):
    g=master()
    master_x=g['X'];take=master_x[:,0]<=np.cosh(radius)*(1+1.e-12)
    ids=np.flatnonzero(take);inv=np.full(len(take),-1,dtype=np.int64);inv[ids]=np.arange(len(ids))
    u,v=g['edge_u'],g['edge_v']; edges=take[u]&take[v];u,v=inv[u[edges]],inv[v[edges]]
    faces=g['F'];faces=inv[faces[np.all(take[faces],axis=1)]]
    parity=g['parity'][ids]
    A=sparse.coo_matrix((np.ones(len(u)*2),(np.r_[u,v],np.r_[v,u])),shape=(len(ids),len(ids))).tocsr()
    D=sparse.csr_matrix((np.tile([1.,-1.],len(u)),(np.repeat(np.arange(len(u)),2),np.c_[u,v].ravel())),shape=(len(u),len(ids)))
    return dict(X=master_x[ids],rho=np.arccosh(master_x[ids,0]),n=len(ids),A=A,F=faces,D=D,edge_u=u,edge_v=v,
                parity=parity,rows0=np.flatnonzero(parity==0),cols0=np.flatnonzero(parity==1),deg=np.diff(A.indptr),ids=ids)

def map_old(cx):
    with np.load(ROOT/'scalable_layout/fixed_R5p50/wire_layout.npz') as b:
        dist,idx=cKDTree(cx['X'][:,1:]).query(b['X'][:,1:])
        assert dist.max()<2e-7 and len(np.unique(idx))==len(idx)
        np.testing.assert_array_equal(b['parity'],cx['parity'][idx])
        return idx,b['slots']

if __name__=='__main__':
    with threadpool_limits(limits=1):generate()
