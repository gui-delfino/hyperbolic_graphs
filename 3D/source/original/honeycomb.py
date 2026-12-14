"""Validated vertex balls and square/cube complexes for the {4,3,5} honeycomb.

Geometry adapted from the user-provided generator. Hyperbolic curvature is -1.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from time import perf_counter
import hashlib
import json

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

ETA = np.diag([-1., 1., 1., 1.])
# Adjacent icosahedral directions have dot product 1/sqrt(5).
# Orthogonality of their dual face normals requires tanh(a/2)^2=1/sqrt(5).
EDGE_LENGTH = float(2 * np.arctanh(5.0 ** (-0.25)))

def _icosahedron():
    g = (1.0 + np.sqrt(5.0)) / 2.0
    u = np.array([[0., i, j*g] for i in (-1., 1.) for j in (-1., 1.)]
               + [[i, j*g, 0.] for i in (-1., 1.) for j in (-1., 1.)]
               + [[j*g, 0., i] for i in (-1., 1.) for j in (-1., 1.)])
    return u / np.linalg.norm(u, axis=1)[:, None]


class _PointIndex:
    """Tolerance search in spatial hyperboloid coordinates, not rounded keys alone."""
    def __init__(self, tolerance=1.e-7):
        self.tolerance = float(tolerance)
        self.points = []
        self.buckets = {}
        self.offsets = np.array(list(product((-1, 0, 1), repeat=3)))

    def add(self, x):
        key = np.floor(x[1:] / self.tolerance).astype(np.int64)
        for near in key + self.offsets:
            for j in self.buckets.get(tuple(near), ()):
                if np.max(np.abs(self.points[j][1:] - x[1:])) < self.tolerance:
                    return j, False
        j = len(self.points)
        self.points.append(np.array(x, copy=True))
        self.buckets.setdefault(tuple(key), []).append(j)
        return j, True


@dataclass
class HoneycombBall:
    adjacency: sp.csr_matrix
    X: np.ndarray
    radius: float
    diagnostics: dict

    @property
    def n_vertices(self):
        return self.adjacency.shape[0]

    @property
    def rho(self):
        return np.arccosh(np.maximum(self.X[:, 0], 1.0))

    @property
    def poincare(self):
        return self.X[:, 1:] / (self.X[:, 0, None] + 1.0)


def honeycomb_ball(R=5.0, max_vertices=250000, tolerance=1.e-7, verbose=True):
    """Generate a geodesic VERTEX ball of the {4,3,5} honeycomb.

    The Voronoi cells of these vertices are the right-angled dodecahedra of
    the dual {5,3,4} tessellation. Reflecting a cell center across its 12 faces
    gives its 12 honeycomb neighbors. Adjacent face reflections commute,
    producing the squares of the original cubic honeycomb, not a tree.

    Center balls in a Voronoi tessellation are connected under descent toward
    the central cell, so the radial pruning does not omit interior vertices.
    Every retained vertex has all 12 possible neighbors examined explicitly.
    Boundary cells are intentionally cut; complete cubic cells are NOT the
    truncation criterion. Complete interior graph stencils are checked.

    Numerical validation is performed before returning. The default vertex
    cap admits R=6.5 but prevents an accidental multi-million-vertex run.
    """
    if not np.isfinite(R) or R <= 0:
        raise ValueError('R must be positive and finite.')
    if not (0 < tolerance < 1.e-4):
        raise ValueError('Use a small positive coordinate tolerance (<1e-4).')
    t0 = perf_counter()
    u = _icosahedron()
    a = EDGE_LENGTH
    normals = np.column_stack((np.full(12, np.sinh(a/2)), np.cosh(a/2)*u))
    mirrors = [np.eye(4)-2*np.outer(n, n@ETA) for n in normals]
    neighbors0 = np.column_stack((np.full(12, np.cosh(a)), np.sinh(a)*u))
    index = _PointIndex(tolerance)
    index.add(np.array([1., 0., 0., 0.]))
    transforms = [np.eye(4)]
    edges = []
    current = 0
    cutoff = np.cosh(R) * (1.0 + 1.e-12)
    while current < len(transforms):
        T = transforms[current]
        neighbors = neighbors0 @ T.T
        for k, x in enumerate(neighbors):
            if x[0] > cutoff:
                continue
            j, is_new = index.add(x)
            if is_new:
                if len(index.points) > max_vertices:
                    raise MemoryError('Vertex cap reached; reduce R or explicitly increase max_vertices.')
                transforms.append(T @ mirrors[k])
            edges.append((current, j))
        current += 1
    X = np.asarray(index.points)
    n = len(X)
    if edges:
        e = np.asarray(edges, dtype=np.int64)
        A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    else:
        A = sp.csr_matrix((n, n), dtype=float)
    del transforms, index, edges
    A.sort_indices()
    degree = np.asarray(A.sum(axis=1)).ravel()
    if (A-A.T).nnz or np.any(A.diagonal()) or (A.nnz and np.max(A.data) != 1):
        raise RuntimeError('Asymmetry, self-edge, or duplicate edge: geometry validation failed.')
    if np.any(degree > 12):
        raise RuntimeError('A vertex has more than 12 neighbors.')
    rho = np.arccosh(np.maximum(X[:, 0], 1.0))
    protected = rho < R-a-1.e-8
    if not np.all(degree[protected] == 12):
        raise RuntimeError('An interior stencil is incomplete. Do not use this graph for fitting.')
    graph_r = shortest_path(A, directed=False, unweighted=True, indices=0)
    row, col = A.nonzero()
    if not np.all(np.isfinite(graph_r)) or not np.all(np.abs(graph_r[row]-graph_r[col]) == 1):
        raise RuntimeError('Connectivity/bipartiteness validation failed.')
    if len(row):
        edge_cosh = X[row, 0]*X[col, 0] - np.sum(X[row, 1:]*X[col, 1:], axis=1)
        edge_error = float(np.max(np.abs(edge_cosh-np.cosh(a))))
    else:
        edge_error = 0.0
    norm_error = float(np.max(np.abs(X[:, 0]**2-np.sum(X[:, 1:]**2, axis=1)-1)))
    if max(edge_error, norm_error) > 1.e-5:
        raise RuntimeError('Hyperboloid precision loss; use a smaller radius or a higher-precision generator.')
    report = dict(n_vertices=n, n_edges=int(A.nnz//2), radius=float(R),
                  edge_length=float(a), full_degree_vertices=int(np.sum(degree == 12)),
                  protected_vertices=int(protected.sum()), protected_stencils_passed=True,
                  symmetric=True, connected=True, bipartite=True,
                  max_edge_cosh_error=edge_error, max_hyperboloid_error=norm_error,
                  seconds=float(perf_counter()-t0))
    if verbose:
        print(f'R={R:g}: {n:,} vertices; {int((degree==12).sum()):,} full-degree sites; '
              f'geometry checks passed.', flush=True)
    return HoneycombBall(A, X, float(R), report)


def jsonable(x):
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.ndarray): return jsonable(x.tolist())
    if isinstance(x, np.generic): return jsonable(x.item())
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), indent=2, allow_nan=False))


def array_hash(*arrays):
    hsh = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        hsh.update(str(a.shape).encode()); hsh.update(a.dtype.str.encode()); hsh.update(a.tobytes())
    return hsh.hexdigest()


def sparse_maxabs(A):
    return float(np.max(np.abs(A.data))) if A.nnz else 0.


def require_zero(A, name):
    A = A.tocsr(); A.eliminate_zeros()
    if A.nnz:
        raise AssertionError(f'{name} failed: {A.nnz} nonzero entries.')


def list_csr(lists):
    lengths = np.array([len(v) for v in lists], dtype=np.int64)
    ptr = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    ids = np.concatenate([np.asarray(v, dtype=np.int64) for v in lists]) if ptr[-1] else np.empty(0, np.int64)
    return ptr, ids


def build_complex(ball, verbose=True):
    """Reconstruct actual square 2-faces; never infer faces from a planar drawing."""
    A = sp.csr_matrix(ball.adjacency, dtype=np.int64)
    A.sum_duplicates(); A.sort_indices()
    n = A.shape[0]; X = np.asarray(ball.X, float)
    if A.shape != (n, n) or X.shape != (n, 4):
        raise ValueError('Need a square adjacency AND matching (N,4) hyperboloid coordinates.')
    require_zero(A-A.T, 'Adjacency symmetry')
    if np.any(A.diagonal()) or np.any(A.data != 1):
        raise ValueError('Adjacency must already be a simple 0/1 graph; no silent edge repair.')
    distance = shortest_path(A, directed=False, unweighted=True, indices=0)
    if not np.all(np.isfinite(distance)):
        raise ValueError('The retained graph is disconnected.')
    parity = distance.astype(np.int64) % 2
    ii, jj = A.nonzero()
    if np.any(parity[ii] == parity[jj]):
        raise ValueError('The graph is not bipartite.')
    rows = np.flatnonzero(parity == 0).astype(np.int64)
    cols = np.flatnonzero(parity == 1).astype(np.int64)
    deg = np.diff(A.indptr).astype(np.int64)
    nbrs = [A.indices[A.indptr[v]:A.indptr[v+1]] for v in range(n)]
    sets = [set(map(int, v)) for v in nbrs]
    face_hits = Counter(); completion = [dict() for _ in range(n)]
    max_coordinate_error = 0.; max_link_error = 0.
    for x in range(n):
        nb = nbrs[x]
        if len(nb) < 2: continue
        Y = X[nb]
        cd = X[x, 0]*Y[:, 0] - Y[:, 1:] @ X[x, 1:]
        T = Y-cd[:, None]*X[x]
        norm = np.sum(T[:, 1:]**2, axis=1)-T[:, 0]**2
        if np.any(norm <= 0): raise AssertionError('Nonspacelike edge tangent.')
        T /= np.sqrt(norm)[:, None]
        gram = T[:, 1:]@T[:, 1:].T - T[:, 0, None]*T[None, :, 0]
        for ia, ib in combinations(range(len(nb)), 2):
            err = abs(gram[ia, ib]-1/np.sqrt(5.))
            if err > 1.e-6: continue
            a, b = int(nb[ia]), int(nb[ib])
            common = (sets[a] & sets[b]) - {x}
            if not common: continue  # fourth vertex genuinely outside this retained patch
            if len(common) != 1:
                raise AssertionError(f'Ambiguous square at {x,a,b}: {common}')
            w = next(iter(common))
            # Independent geometric check: commuting right-angle dual mirrors give w=a+b-x.
            cerr = float(np.max(np.abs(X[w]-(X[a]+X[b]-X[x]))))
            if cerr > 2.e-6: raise AssertionError('Common neighbor is not the geometric square corner.')
            max_coordinate_error = max(max_coordinate_error, cerr)
            max_link_error = max(max_link_error, float(err))
            identity = tuple(sorted((x, a, b, w)))
            face_hits[identity] += 1
            completion[x][tuple(sorted((a, b)))] = w
    if not face_hits: raise ValueError('No complete square faces: increase R.')
    if set(face_hits.values()) != {4}:
        raise AssertionError('Each square must be independently recognized at ALL four corners.')
    # Independent combinatorial enumeration of every 4-cycle in this particular graph.
    common_cols = defaultdict(list)
    for v in cols:
        for u1, u2 in combinations(nbrs[v], 2):
            common_cols[(int(u1), int(u2))].append(int(v))
    four_cycles = set()
    for (u1, u2), vv in common_cols.items():
        for v1, v2 in combinations(vv, 2):
            four_cycles.add(tuple(sorted((u1, u2, v1, v2))))
    if four_cycles != set(face_hits):
        raise AssertionError('Geometric square set != exhaustive 4-cycle set; do not continue.')
    F = []
    for face in face_hits:
        uv = sorted(v for v in face if parity[v] == 0)
        vv = sorted(v for v in face if parity[v] == 1)
        if len(uv) != 2 or len(vv) != 2: raise AssertionError('Invalid face bipartition.')
        F.append(uv+vv)
    F = np.array(sorted(F), dtype=np.int64)
    face_id = {tuple(sorted(f)): k for k, f in enumerate(F)}
    edge_u = np.repeat(rows, deg[rows])
    edge_v = np.concatenate([nbrs[u] for u in rows]).astype(np.int64)
    ne = len(edge_u); nf = len(F)
    edge_id = {(int(u), int(v)): k for k, (u, v) in enumerate(zip(edge_u, edge_v))}
    # Oriented edge is column v -> row u: (D phi)_e = phi_u - phi_v.
    D = sp.csr_matrix((np.tile([1, -1], ne),
                       (np.repeat(np.arange(ne), 2), np.column_stack((edge_u, edge_v)).ravel())),
                      shape=(ne, n), dtype=np.int64)
    eface = np.array([[edge_id[(int(u1), int(v1))], edge_id[(int(u1), int(v2))],
                       edge_id[(int(u2), int(v2))], edge_id[(int(u2), int(v1))]]
                      for u1, u2, v1, v2 in F], dtype=np.int64)
    C = sp.csr_matrix((np.tile([1, -1, 1, -1], nf),
                       (np.repeat(np.arange(nf), 4), eface.ravel())), shape=(nf, ne), dtype=np.int64)
    require_zero(C@D, 'Boundary of a square boundary (C D = 0)')
    vf = [[] for _ in range(n)]
    for f, vv in enumerate(F):
        for v in vv: vf[v].append(f)
    incidence = np.array([len(v) for v in vf])
    rho = ball.rho
    deep = rho < ball.radius-2*EDGE_LENGTH-1.e-8
    if np.any(incidence > 30) or np.any(incidence[deep] != 30):
        raise AssertionError('Invalid bulk square incidence; should be 30 per deep vertex.')
    edge_incidence = np.asarray(abs(C).sum(axis=0)).ravel()
    if np.any(edge_incidence > 5): raise AssertionError('More than five squares on an edge.')
    # Reconstruct complete cubes from link triangles, not from arbitrary graph cycles.
    cubes = set()
    for x in range(n):
        comp = completion[x]
        for a, b, c in combinations(nbrs[x], 3):
            a, b, c = int(a), int(b), int(c)
            keys = [(a, b), (a, c), (b, c)]
            if not all(k in comp for k in keys): continue
            ab, ac, bc = [comp[k] for k in keys]
            seven = {x, a, b, c, ab, ac, bc}
            common = (sets[ab] & sets[ac] & sets[bc])-seven
            if not common: continue
            if len(common) != 1: raise AssertionError('Ambiguous cube completion.')
            abc = next(iter(common))
            if np.max(np.abs(X[abc]-(X[a]+X[b]+X[c]-2*X[x]))) > 3.e-6:
                raise AssertionError('Nongeometric cube completion.')
            cube = tuple(sorted(seven | {abc}))
            if len(cube) != 8: raise AssertionError('Cube has !=8 vertices.')
            cubes.add(cube)
    cubes = np.array(sorted(cubes), dtype=np.int64).reshape(-1, 8)
    cr, cf, cs = [], [], []
    for k, cube in enumerate(cubes):
        ss = set(cube)
        facets = sorted({f for v in cube for f in vf[v] if set(F[f]).issubset(ss)})
        if len(facets) != 6: raise AssertionError('Cube has !=6 retained square faces.')
        emap = defaultdict(list)
        for f in facets:
            for ee, sg in zip(eface[f], [1, -1, 1, -1]): emap[int(ee)].append((f, sg))
        if len(emap) != 12 or any(len(v) != 2 for v in emap.values()):
            raise AssertionError('Invalid cube-edge incidence.')
        sign = {facets[0]: 1}
        while len(sign) < 6:
            old = len(sign)
            for pair in emap.values():
                (f, sf), (g, sg) = pair
                if f in sign and g not in sign: sign[g] = -sign[f]*sf*sg
                elif g in sign and f not in sign: sign[f] = -sign[g]*sg*sf
            if len(sign) == old: raise AssertionError('Cannot orient cube boundary.')
        for f in facets: cr.append(k); cf.append(f); cs.append(sign[f])
    S3 = sp.csr_matrix((cs, (cr, cf)), shape=(len(cubes), nf), dtype=np.int64)
    require_zero(S3@C, 'Boundary of a cube boundary (S3 C = 0)')
    ci = np.bincount(cubes.ravel(), minlength=n)
    cdeep = rho < ball.radius-3*EDGE_LENGTH-1.e-8
    if np.any(ci > 20) or np.any(ci[cdeep] != 20):
        raise AssertionError('Invalid cube incidence (20 per sufficiently deep vertex).')
    ptr, fids = list_csr(vf)
    report = dict(n_vertices=n, n_edges=ne, n_faces=nf, n_complete_cubes=len(cubes),
                  every_face_recognized_at_four_corners=True, exhaustive_4cycles_equal_faces=True,
                  deep_vertices_30_faces=int(deep.sum()), deep_vertices_20_cubes=int(cdeep.sum()),
                  max_fourth_corner_coordinate_error=max_coordinate_error,
                  max_link_cosine_error=max_link_error, square_boundary_identity=True,
                  cube_boundary_identity=True, all_assertions_passed=True)
    if verbose: print(json.dumps(report, indent=2))
    return dict(ball=ball, A=A, X=X, n=n, deg=deg, parity=parity, rows0=rows, cols0=cols,
                F=F, cubes=cubes, D=D, C=C, S3=S3, eface=eface, edge_u=edge_u, edge_v=edge_v,
                vf_ptr=ptr, vf_ids=fids, nbrs=nbrs, report=report,
                face_hash=array_hash(F), graph_hash=array_hash(A.indptr, A.indices, X))
