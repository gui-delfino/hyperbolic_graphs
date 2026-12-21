#!/usr/bin/env python3
"""Independent numerical audit of the 2D layered GIG graph and wire exports.

Requires NumPy and SciPy. Does not import or execute the package's code.
Usage: python3 verify_tessellation.py --root /path/to/2D --output checks.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, load_npz
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def crossing_count(J):
    """Inclusive intersections of the minimal horizontal/vertical spans."""
    r,c=J.nonzero(); nr,nc=J.shape
    left=np.full(nr,nc,np.int64);right=np.full(nr,-1,np.int64)
    bottom=np.full(nc,nr,np.int64);top=np.full(nc,-1,np.int64)
    np.minimum.at(left,r,c);np.maximum.at(right,r,c)
    np.minimum.at(bottom,c,r);np.maximum.at(top,c,r)
    require(np.all(right>=0) and np.all(top>=0),'Isolated wire')
    starts=np.argsort(bottom);stops=np.argsort(top)
    tree=np.zeros(nc+1,np.int64)
    def add(j,delta):
        j=int(j)+1
        while j<=nc:
            tree[j]+=delta;j+=j&-j
    def prefix(j):
        s=0;j=int(j)
        while j:
            s+=int(tree[j]);j-=j&-j
        return s
    a=b=total=0
    for i in range(nr):
        while a<nc and bottom[starts[a]]<=i:
            add(starts[a],1);a+=1
        while b<nc and top[stops[b]]<i:
            add(stops[b],-1);b+=1
        total+=prefix(right[i]+1)-prefix(left[i])
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'metadata/geometry_validation.json')
    args=p.parse_args();root=args.root
    ref=root/'source/packed_hyperbolic_standalone/packed_hyperbolic/data/reference_graph.npz'
    with np.load(ref,allow_pickle=False) as f:g={k:f[k] for k in f.files}
    e,f=g['edges'],g['faces'];n=len(g['theta']);ne=len(e);nf=len(f)
    require(e.shape==(ne,2) and f.shape==(nf,4),'Unexpected edge/face dimensions')
    require(e.min()>=0 and e.max()<n and f.min()>=0 and f.max()<n,'Out-of-range vertex')
    require(np.all(e[:,0]!=e[:,1]),'Self edge')
    keys=np.sort(e.min(axis=1).astype(np.int64)*n+e.max(axis=1))
    require(np.all(np.diff(keys)>0),'Duplicate undirected edge')
    require(np.all(g['parity'][e[:,0]]!=g['parity'][e[:,1]]),'Not bipartite')
    A=csr_matrix((np.ones(2*ne,np.uint8),(e.ravel(),e[:,::-1].ravel())),shape=(n,n))
    require(connected_components(A,directed=False,return_labels=False)==1,'Disconnected reference')
    deg=np.diff(A.indptr)
    require(np.all((deg>=1)&(deg<=5)),'Degree outside 1..5')
    rho=g['shell_radii'][g['shell']];theta=g['theta']
    ell=2*np.arccosh(np.cos(np.pi/4)/np.sin(np.pi/5))
    u,v=e.T
    coshd=np.cosh(rho[u]-rho[v])+2*np.sinh(rho[u])*np.sinh(rho[v])*np.sin((theta[u]-theta[v])/2)**2
    length_error=float(np.max(abs(np.arccosh(coshd)-ell)))
    require(length_error<1e-8,'Incorrect hyperbolic edge length')
    z=np.tanh(rho/2)*np.exp(1j*theta)
    zf=z[f];prev=np.roll(zf,1,axis=1);nxt=np.roll(zf,-1,axis=1)
    wp=(prev-zf)/(1-np.conj(zf)*prev);wn=(nxt-zf)/(1-np.conj(zf)*nxt)
    angles=np.angle(wp*np.conj(wn))
    angle_error=float(np.max(abs(angles-2*np.pi/5)))
    require(angle_error<1e-8,'Incorrect or inconsistently oriented square corners')
    require(np.all(np.diff(np.sort(f,axis=1),axis=1)>0),'Repeated corner in a face')
    sides=np.stack((f,np.roll(f,-1,axis=1)),axis=-1).reshape(-1,2)
    side_keys=sides.min(axis=1).astype(np.int64)*n+sides.max(axis=1)
    positions=np.searchsorted(keys,side_keys)
    require(np.all(positions<ne) and np.array_equal(keys[positions],side_keys),'Face side missing')
    oriented=sides[:,0].astype(np.int64)*n+sides[:,1]
    require(len(np.unique(oriented))==len(oriented),'Two faces on same oriented side')
    incidence=np.bincount(positions,minlength=ne)
    require(incidence.max()<=2,'An edge belongs to more than two faces')
    vertex_faces=np.bincount(f.ravel(),minlength=n)
    require(vertex_faces.max()==5 and np.all(deg[vertex_faces==5]==5),'Interior vertex condition')
    require(n-ne+nf==1,'Euler characteristic is not one')
    # Independently regenerate all five neighbor positions from one known
    # edge at every vertex by rotations in a vertex-centered disk chart.
    first=np.full(n,n,np.int64)
    np.minimum.at(first,e[:,0],e[:,1]);np.minimum.at(first,e[:,1],e[:,0])
    w=(z[first]-z)/(1-np.conj(z)*z[first])
    w=w[:,None]*np.exp(2j*np.pi*np.arange(5)/5)
    predicted=(z[:,None]+w)/(1+np.conj(z[:,None])*w)
    cutoff=11.8584
    inside=abs(predicted)<np.tanh(cutoff/2)
    candidates=predicted[inside]
    dist,ids=cKDTree(np.column_stack((z.real,z.imag))).query(
        np.column_stack((candidates.real,candidates.imag)))
    coordinate_error=float(dist.max())
    require(coordinate_error<1e-9,'Missing expected tessellation vertex')
    src=np.broadcast_to(np.arange(n)[:,None],predicted.shape)[inside]
    predicted_keys=np.minimum(src,ids)*n+np.maximum(src,ids)
    loc=np.searchsorted(keys,predicted_keys)
    require(len(candidates)==2*ne and np.all(loc<ne) and np.array_equal(keys[loc],predicted_keys),
            'The stored graph is not the full induced tessellation patch')
    report=dict(reference=dict(vertices=n,undirected_edges=ne,square_faces=nf,
        euler_characteristic=n-ne+nf,cutoff=cutoff,edge_length_curvature_minus_one=float(ell),
        max_edge_length_error=length_error,max_square_angle_error_rad=angle_error,
        max_regenerated_neighbor_coordinate_error=coordinate_error,
        checked_directed_neighbors=len(candidates),vertices_with_five_complete_faces=int(sum(vertex_faces==5)),
        degree_histogram={str(int(k)):int(v) for k,v in zip(*np.unique(deg,return_counts=True))},
        reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest()),layouts=[])
    records=json.loads((root/'metadata/layouts.json').read_text())
    for record in records:
        count=int(record['vertices']);ee=e[e.max(axis=1)<count]
        require(int(np.count_nonzero(rho<=float(record['rho_cut'])))==count,'Radial cutoff count mismatch')
        aa=load_npz(root/record['vertex_adjacency_file']).tocsr()
        jj=load_npz(root/record['wire_junction_file']).tocsr()
        with np.load(root/record['wire_order_file'],allow_pickle=False) as order:
            rows=order['row_vertex_ids'];cols=order['column_vertex_ids']
            require(np.array_equal(order['row_slot_um'],np.arange(len(rows))),'Row pitch')
            require(np.array_equal(order['column_slot_um'],np.arange(len(cols))),'Column pitch')
        require(np.array_equal(np.sort(np.r_[rows,cols]),np.arange(count)),'Wire IDs not a partition')
        require(np.all(g['parity'][rows]==0) and np.all(g['parity'][cols]==1),'Wire-family mismatch')
        expected=csr_matrix((np.ones(2*len(ee),np.uint8),
            (ee.ravel(),ee[:,::-1].ravel())),shape=(count,count))
        require(aa.shape==expected.shape and (aa!=expected).nnz==0,'Changed graph adjacency')
        require(np.all(aa.data==1) and np.all(jj.data==1),'Nonbinary matrix')
        require(jj.shape==(len(rows),len(cols)) and jj.nnz==len(ee),'Wrong junction matrix shape/count')
        require((aa[rows,:][:,cols]!=jj).nnz==0,'Junction matrix and vertex adjacency differ')
        span_crossings=crossing_count(jj)
        require(span_crossings==jj.nnz,'Unintended segment intersections')
        cc=connected_components(aa,directed=False,return_labels=False)
        require(cc==1,'Disconnected exported graph')
        report['layouts'].append(dict(vertices=count,undirected_edges=len(ee),
            cutoff=record['rho_cut'],connected=True,exact_induced_adjacency=True,
            exact_wire_mapping=True,intended_junctions=jj.nnz,
            segment_intersections=span_crossings,unintended_intersections=0,
            radial_cutoff_count_verified=True))
        print('PASS N='+str(count)+': induced {4,5} graph, exact A/J mapping, no extra crossings',flush=True)
    report['all_checks_passed']=True
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('ALL',len(records),'LAYOUTS PASS; geometric errors:',length_error,angle_error,coordinate_error)


if __name__=='__main__':main()
