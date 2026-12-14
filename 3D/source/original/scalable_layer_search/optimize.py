"""Reproduce the selected loop-first nested wire layout through R=5.50."""
from pathlib import Path
import argparse
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu
from numba import njit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scan_coulomb_radius import load_radius
from strict_loop_radius_scan import add_face_incidence
from wire_layout import positions


def extended_orders(cx, ids, core_ids, core_slots):
    """Extend row and column labels and reserve wire gaps at low-cost cuts."""
    radii = np.arccosh(cx["X"][:, 0])
    inner = radii <= 5. + 1.e-10
    labels = np.zeros(len(ids))
    core_indices = np.searchsorted(ids, core_ids)
    np.testing.assert_array_equal(ids[core_indices], core_ids)
    labels[core_indices] = core_slots
    faces = cx["F"]
    left = np.r_[faces[:, 0], faces[:, 2]]
    right = np.r_[faces[:, 1], faces[:, 3]]
    graph = sp.coo_matrix((np.ones(len(left)), (left, right)), shape=cx["A"].shape).tocsr()
    lap = csgraph.laplacian(graph + graph.T).tocsc()
    added = np.flatnonzero(~inner & (lap.diagonal() > 0))
    restricted = lap[added][:, added] + 1.e-9 * sp.eye(len(added), format="csc")
    labels[added] = splu(restricted).solve(-lap[added][:, inner] @ labels[inner])

    core_faces = faces[np.all(inner[faces], axis=1)]
    face_weight = 4. ** (2 * (5. - np.minimum(5., radii[core_faces].max(1))))
    orders = []
    for side in range(2):
        vertices = np.flatnonzero(cx["parity"] == side)
        leaf = vertices[cx["deg"][vertices] == 1]
        inside = vertices[inner[vertices] & (cx["deg"][vertices] > 1)]
        outside = vertices[~inner[vertices] & (cx["deg"][vertices] > 1)]
        inside = inside[np.argsort(labels[inside], kind="stable")]
        outside = outside[np.argsort(labels[outside], kind="stable")]
        rank = np.zeros(cx["n"], dtype=int)
        rank[inside] = np.arange(len(inside))
        a, b = rank[core_faces[:, 2*side : 2*side+2]].T
        lower, upper = np.minimum(a, b), np.maximum(a, b)
        c, d = labels[core_faces[:, 2*(1-side) : 2*(1-side)+2]].T
        # A unit gap across a rectangle raises its squared area by
        # (2 * parallel span + 1) * opposite span ** 2.
        marginal = (2*(upper-lower) + 1) * (c-d)**2 * face_weight
        increase = np.bincount(lower, marginal, minlength=len(inside))
        decrease = np.bincount(upper, marginal, minlength=len(inside))
        load = np.cumsum(increase - decrease)
        stress = np.r_[load[0], load[:-1], load[-2]]
        median = np.median(stress)
        weights = (np.maximum(stress, .2*median) / median)**(-.65)
        cumulative = np.cumsum(weights)/np.sum(weights)
        gap = np.searchsorted(cumulative, (np.arange(len(outside))+.5)/len(outside))
        key = np.zeros(cx["n"])
        key[inside] = np.arange(len(inside))
        key[outside] = gap-.4
        active = np.r_[inside, outside]
        orders.append(np.r_[active[np.argsort(key[active], kind="stable")], leaf])
    return orders


@njit(cache=True)
def cost(a,w,cap):
    z=a/40000.
    t=(a/cap)**2
    return w*z*z + t*t*t

@njit(cache=True)
def sweeps(row,col,p,F,ptr,ids,w,cap,T,draws,seed):
    np.random.seed(seed)
    nfaces=len(F);seen=np.zeros(nfaces,np.int64);acc=0
    ar=np.abs((p[F[:,0]]-p[F[:,1]])*(p[F[:,2]]-p[F[:,3]]))
    for i in range(draws):
        r=np.random.random() < .5
        ords=row if r else col
        n=len(ords);off=0 if r else 2
        # Visit random faces, biasing towards larger normalized errors by tournaments.
        fi=np.random.randint(nfaces)
        if np.random.random()<.40:
            high=cost(ar[fi],w[fi],cap[fi])
            for z in range(7):
                g=np.random.randint(nfaces); eg=cost(ar[g],w[g],cap[g])
                if eg>high:
                    fi=g;high=eg
        u=F[fi,off+np.random.randint(2)]
        other=F[fi,off] if u==F[fi,off+1] else F[fi,off+1]
        source=p[u]; rj=np.random.random()
        if rj<.25:
            j=p[other]+np.random.randint(-15,16)
        elif rj<.5:
            j=np.random.randint(min(source,p[other]),max(source,p[other])+1)
        elif rj<.93:
            wid=2+int((n//5)**np.random.random())
            j=source+np.random.randint(-wid,wid+1)
        else:
            j=np.random.randint(n)
        j=max(0,min(n-1,j));v=ords[j]
        if u==v:continue
        a=p[u];b=p[v];p[u]=b;p[v]=a
        delta=0.
        for vert in (u,v):
            for k in range(ptr[vert],ptr[vert+1]):
                f=ids[k]
                if seen[f]==i+1:continue
                seen[f]=i+1
                z=F[f];trial=abs((p[z[1]]-p[z[0]])*(p[z[3]]-p[z[2]]))
                delta+=cost(trial,w[f],cap[f])-cost(ar[f],w[f],cap[f])
        if delta<0 or (T>0 and np.random.random()<np.exp(-delta/T)):
            acc+=1;ords[a]=v;ords[b]=u
            for vert in (u,v):
                for k in range(ptr[vert],ptr[vert+1]):
                    f=ids[k];z=F[f];ar[f]=abs((p[z[1]]-p[z[0]])*(p[z[3]]-p[z[2]]))
        else:
            p[u]=a;p[v]=b
    return acc


def refine(cx, rows, columns, endpoint, strength, inner_weight, inner_cut, epochs, seed):
    add_face_incidence(cx)
    rng = np.random.default_rng(seed)
    slots = positions(cx, rows, columns)
    radius = np.arccosh(cx["X"][:, 0])[cx["F"]].max(1)
    scale = 4.e4 * np.exp(np.log(strength) * (np.maximum(5., radius)-5.) / max(.01, endpoint-5.))
    scale *= inner_weight**(-np.maximum(0., 5.-np.maximum(radius, inner_cut)))
    weight = (4.e4/scale)**2
    for epoch in range(epochs):
        temperature = .02*(.000001/.02)**((epoch%16)/15) * (.6**(epoch//16))
        sweeps(rows, columns, slots, cx["F"], cx["vf_ptr"], cx["vf_ids"],
               weight, 3*scale, temperature, 600000, int(rng.integers(2**31-1)))
    return slots


def build(output):
    core, _, _, core_ids = load_radius(5.)
    with np.load(ROOT / "strict_loop_first_radius_1nT/R_5.000000/frozen_layout.npz") as z:
        np.testing.assert_array_equal(z["master_vertex_ids"], core_ids)
        seed_slots = positions(core, z["rows"], z["cols"])
    key = seed_slots + 1.e6 * (core["deg"] == 1)
    seed = [v[np.argsort(key[v], kind="stable")] for v in (core["rows0"], core["cols0"])]
    core_slots = refine(core, *seed, 5., 1., 5., 3.8, 64, 1007)
    outer, _, _, ids = load_radius(5.50)
    orders = extended_orders(outer, ids, core_ids, core_slots)
    slots = refine(outer, *orders, 5.5, 6., 4., 0., 80, 1012)
    np.savez_compressed(output, master_ids=ids, slots=slots, endpoint=5.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(limits=1):
        build(parser.parse_args().output)
