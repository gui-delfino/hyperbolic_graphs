#!/usr/bin/env python3
"""Compute the three magnetic-field figures from the lattice model, from scratch.

Dependencies:
    python3 -m pip install numpy scipy pandas matplotlib numba threadpoolctl

Full publication-grid calculation:
    python3 compute_three_magnetic_figures.py --output-dir new_run

Reduced-grid end-to-end check (same R=5 geometry and 64 sources):
    python3 compute_three_magnetic_figures.py --quick --output-dir check_run

Approximately uniform angular sources, preserving the random sample's radial layers:
    python3 compute_three_magnetic_figures.py --source-selection uniform --output-dir uniform_run

Recompute only the zero-field lattice-correction plot with those sources:
    python3 compute_three_magnetic_figures.py --source-selection uniform --zero-field-only --output-dir uniform_zero

Change the radius for a zero-field scan with the latest 1024-source design:
    python3 compute_three_magnetic_figures.py --radius 5.2 --n-sources 1024 --source-selection uniform-matched-2048 --zero-field-only --output-dir zero_R5p2

Choose a thinner boundary measurement shell:
    python3 compute_three_magnetic_figures.py --radius 5.2 --outer-shell-width 1.0 --n-sources 1024 --source-selection uniform-matched-2048 --zero-field-only --output-dir zero_R5p2_w1

Compare 64, 128, 256 and 512 uniform sources at fixed radial-layer fractions:
    python3 compute_three_magnetic_figures.py --source-convergence --output-dir uniform_convergence

Extend that comparison to larger uniform source sets:
    python3 compute_three_magnetic_figures.py --source-convergence --convergence-counts 512 1024 2048 --output-dir uniform_convergence_large
If a radial layer lacks enough vertices, its quota is reduced and reassigned
to the nearest layer, with exactly the same adjusted fractions at every count.

Compute the full magnetic grid with the latest 1024-source design:
    python3 compute_three_magnetic_figures.py --n-sources 1024 --source-selection uniform-matched-2048 --direct-grid --workers 4 --output-dir magnetic_1024

Optional fresh wire optimization:
    python3 compute_three_magnetic_figures.py --optimize-layout --output-dir new_layout_run

Resume checkpoints created by THIS script in the specified output directory:
    python3 compute_three_magnetic_figures.py --resume --output-dir new_run

No precomputed correlators, exponents, jackknife errors or transition thresholds
are embedded or read from another project. The lattice, magnetic connection,
signed covariances, fits, source-deletion replicates and thresholds are computed
at run time. A new output directory is required unless --resume is explicit.

To reproduce the latest physical setup, the default uses its fixed row/column
wire ordering, supplied below as physical input. Coordinates and the connection
are nevertheless rebuilt and audited. --optimize-layout also recomputes the
ordering; this changes the physical wire configuration and can change results.

Model: the original pinned quadratic Gaussian, G=(T/J)*K^{-1}, with
K=D.T*diag(cos(B*a_per_nT))*D+diag(m^2/J+12-degree).
R=5.0; shell width=1.05; T/J=0.01; wire spacing=1 micrometre; 64 sources.
Every other shell target is used per source. No distance cuts or binning; signed
G is never replaced by abs(G) for fitting, and no negative pairs are removed.
The full logarithmic fit is undefined if any
measured non-self entry is nonpositive; those signed entries are exported.

The full grid uses 33 masses m^2/J=0,0.125,...,4, B spacing 0.125 nT and
0.01 nT near 8 nT, and freshly refines each detected sign-transition bracket.
The zero-field comparison uses the original 17 masses in steps of 0.25.
Jackknife errors omit one complete source column, keep all target rows, and
retain the full-data OLS point estimate. The h^4 curve is isotropic only.

The default magnetic scan generates these three figures, as PNG and PDF:
  1_zero_field_mass_dimension: zero-field numerical data and lattice corrections.
  5_delta_mass_field_contours: Delta map, gray mask through 9 nT, red m^2/J=2.25 line.
  7_delta_vs_B_m2J2p25: Delta versus B at fixed mass, with source-jackknife errors.

The run saves geometry, connection, probes, tables, jackknife replicates,
signed negative/zero entries, and endpoint covariance matrices. Use
--save-all-correlators to also retain every interior-field covariance block;
this substantially increases disk usage. Full-grid computation can take much
longer than plotting. --quick makes a coarse three-mass check, not final figures.
"""


import importlib.util
import sys
from dataclasses import asdict
_REQUIRED=('numpy','scipy','pandas','matplotlib','numba','threadpoolctl')
_missing=[name for name in _REQUIRED if importlib.util.find_spec(name) is None]
if _missing:
    raise SystemExit('Missing packages: '+', '.join(_missing)+'\nInstall with: python3 -m pip install '+' '.join(_REQUIRED))
QUICK_MODE=False
SAVE_ALL_CORRELATORS=False
ACTIVE_CORRELATOR_OUTPUT=None

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product, combinations
from pathlib import Path
from time import perf_counter
import hashlib, json, platform, warnings, shutil
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.constants import h, e
from scipy.sparse.csgraph import shortest_path, reverse_cuthill_mckee
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize, brentq, linear_sum_assignment
from scipy.stats import linregress
from threadpoolctl import threadpool_limits
from numba import njit
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PHI0 = h / (2*e)   # Superconducting flux quantum (SI).
ETA = np.diag([-1., 1., 1., 1.])
EDGE_LENGTH = 2.0 * np.arctanh(5.0 ** (-0.25))
HYPERBOLIC_H = 5.0 ** (-0.25)
HYPERBOLIC_H2 = HYPERBOLIC_H**2
MASS_NORMALIZATION = 8.0 * HYPERBOLIC_H2

@dataclass
class Config:
    # Geometry and physical normalization.
    R: float = 5.0
    spacing_m: float = 1.e-6
    fields_nT: tuple = (0.0,)
    masses_mu: tuple = (0., .25, .5, .75, 1., 1.5, 2., 3.)
    temperature_over_J: float = 0.01

    # Boundary measurement: all target vertices, only n_sources source vertices.
    outer_shell_width: float = 1.05
    n_sources: int = 64
    source_selection: str = 'random'
    seed: int = 24
    plot_mass_mu: float = 1.0

    # Used only if scanning nonzero B. The zero-field run skips wire optimization.
    optimize_at_nT: float = 25.0
    optimization_restarts: int = 3
    optimization_epochs: int = 200
    moves_per_epoch: int = 5000
    polish_moves: int = 150000

    # Pinned-quadratic Gaussian diagnostics (original definitions).
    small_phase_limit: float = 0.35
    saddle_starts: int = 3
    saddle_gradient_tolerance: float = 2.e-7
    output_dir: str = 'honeycomb_unbinned_full_chord_R5'

    def validate(self):
        if self.R <= EDGE_LENGTH or not (self.spacing_m > 0 and self.temperature_over_J > 0):
            raise ValueError('Require R > edge length and positive wire spacing and temperature.')
        if not (0 < self.outer_shell_width < self.R):
            raise ValueError('Require 0 < outer_shell_width < R.')
        if int(self.n_sources) != self.n_sources or self.n_sources < 2:
            raise ValueError('n_sources must be an integer >= 2.')
        if self.source_selection not in ('random', 'uniform', 'uniform-matched-2048'):
            raise ValueError('Unknown source-selection policy.')
        ms = np.asarray(self.masses_mu, dtype=float)
        fs = np.asarray(self.fields_nT, dtype=float)
        if len(ms)==0 or np.any(~np.isfinite(ms)) or np.any(ms<0):
            raise ValueError('Masses must be finite and nonnegative.')
        if len(fs)==0 or np.any(~np.isfinite(fs)) or np.any(fs<0):
            raise ValueError('Fields must be finite and nonnegative.')
        if self.optimize_at_nT < max(fs) or self.optimize_at_nT <= 0:
            raise ValueError('Optimization reporting field must exceed scanned fields.')
        if min(self.optimization_restarts, self.optimization_epochs,
               self.moves_per_epoch, self.polish_moves) < 1:
            raise ValueError('Optimization controls must be positive.')
        return self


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
    if isinstance(x, pd.DataFrame): return jsonable(x.to_dict(orient='records'))
    if isinstance(x, pd.Series): return jsonable(x.to_dict())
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


def positions(cx, rows, cols):
    pos = np.empty(cx['n'], dtype=np.int64)
    pos[rows] = np.arange(len(rows)); pos[cols] = np.arange(len(cols))
    return pos


def layout_geometry(cx, rows, cols):
    pos = positions(cx, rows, cols); F = cx['F']
    signed = ((pos[F[:, 1]]-pos[F[:, 0]])*(pos[F[:, 3]]-pos[F[:, 2]])).astype(np.int64)
    lengths = np.zeros(cx['n'], dtype=np.int64)
    for v, nb in enumerate(cx['nbrs']):
        if len(nb)>1: lengths[v] = np.ptp(pos[nb])
    return pos, signed, lengths


def audit_layout(cx, rows, cols, cfg, verbose=True):
    """Map fixed face IDs to rectangles; verify unwrapped Stokes and cube closure."""
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    if not np.array_equal(np.sort(rows), cx['rows0']) or not np.array_equal(np.sort(cols), cx['cols0']):
        raise AssertionError('Orders must be permutations within their original bipartitions.')
    pos, signed, lengths = layout_geometry(cx, rows, cols)
    A = cx['A']; B = A[rows][:, cols].tocsr(); B.sort_indices()
    nr, nc = B.shape; order = np.r_[rows, cols]
    full = sp.bmat([[sp.csr_matrix((nr, nr)), B], [B.T, sp.csr_matrix((nc, nc))]], format='csr')
    require_zero(full-A[order][:, order], 'Exact graph preservation')
    F = cx['F']
    for ui, vi in ((0, 2), (0, 3), (1, 2), (1, 3)):
        if not np.all(np.asarray(B[pos[F[:, ui]], pos[F[:, vi]]]).ravel() == 1):
            raise AssertionError('A frozen honeycomb face lost a junction.')
    x1, x2 = pos[F[:, 2]], pos[F[:, 3]]
    y1, y2 = pos[F[:, 0]], pos[F[:, 1]]
    xp = np.column_stack((x1, x2, x2, x1))
    yp = np.column_stack((y1, y1, y2, y2))
    twice_area = np.sum(xp*np.roll(yp, -1, axis=1)-yp*np.roll(xp, -1, axis=1), axis=1)
    if not np.array_equal(twice_area, 2*signed): raise AssertionError('Shoelace area check failed.')
    # Centered reference convention. A_phys = (-B*(y-y0),0,0).
    # Horizontal phase profile: theta_u(x)=phi_u-k*B*(y_u-y0)*(x-x0).
    # Vertical profile: theta_v=phi_v. Junction -> a_uv=+k*B*(y_u-y0)*(x_v-x0).
    x0, y0 = (nc-1)/2., (nr-1)/2.
    factor = 2*np.pi*1.e-9*cfg.spacing_m**2/PHI0  # radians / nT / grid^2
    a_geom = factor*(pos[cx['edge_u']]-y0)*(pos[cx['edge_v']]-x0)

    ####################################################################################


    # NEW CHATGPT ADDITION THIS MAKE SURES TO DISTRIBUTE A_ij SO BONDS GO NEGATIVE LATER


    ####################################################################################
    from scipy.sparse.linalg import spsolve

    D = cx["D"].astype(float).tocsr()

    # Original connection: already has the correct plaquette fluxes
    a_geom = factor * (
        (pos[cx["edge_u"]] - y0)
        * (pos[cx["edge_v"]] - x0)
    )
    #a1 = a_geom  # One explicit, fixed centered-wire convention.
    # ---------------------------------------------------------
    # Remove the pure-gradient part: discrete Coulomb gauge
    # ---------------------------------------------------------

    L = (D.T @ D).tocsc()
    rhs = np.asarray(D.T @ a_geom).ravel()

    # L has the constant zero mode. Fix lambda[0] = 0.
    lam = np.zeros(cx["n"])

    Lred = L[1:, 1:]
    rhs_red = rhs[1:]

    lam[1:] = spsolve(Lred, rhs_red)

    a1 = np.asarray(a_geom - D @ lam).ravel()

    #########################################################################################################
    #########################################################################################################







    # ---------------------------------------------------------
    # Checks
    # ---------------------------------------------------------

    theta_target = factor * signed

    print(
        "Stokes error =",
        np.max(np.abs(cx["C"] @ a1 - theta_target))
    )

    print(
        "Coulomb gauge residual =",
        np.max(np.abs(D.T @ a1))
    )

    print(
        "max |a_geom| / pi =",
        np.max(np.abs(a_geom)) / np.pi
    )

    print(
        "max |a_coulomb| / pi =",
        np.max(np.abs(a1)) / np.pi
    )




    theta1 = cx['C']@a1
    err = np.max(np.abs(theta1-factor*signed))
    if err > 2.e-10*max(1., np.max(np.abs(theta1))):
        raise AssertionError('Unwrapped face circulation != field times signed rectangle area.')
    cube_flux = cx['S3']@theta1
    if cube_flux.size and np.max(np.abs(cube_flux)) > 2.e-10*max(1., np.max(np.abs(theta1))):
        raise AssertionError('Signed unwrapped flux does not close on a cube.')
    # Independently recalculate the exact first-1 / last-1 spans from CSR/CSC.
    Br, Bc = B, B.tocsc(); Bc.sort_indices()
    for block, vertices in ((Br, rows), (Bc, cols)):
        for k, v in enumerate(vertices):
            nn = block.indices[block.indptr[k]:block.indptr[k+1]]
            direct = 0 if len(nn)<2 else int(nn[-1]-nn[0])
            if direct != lengths[v]: raise AssertionError('First/last-1 span mismatch.')
    # Count unintended geometric crossings: these are NOT Josephson junctions.
    low = np.array([pos[cx['nbrs'][v]].min() for v in cols])
    high = np.array([pos[cx['nbrs'][v]].max() for v in cols])
    crossings = 0
    for r, u in enumerate(rows):
        nn = pos[cx['nbrs'][u]]; l, hi = int(nn.min()), int(nn.max())
        crossings += int(np.count_nonzero((low[l:hi+1] <= r)&(r <= high[l:hi+1])))-len(nn)
    areas_m2 = np.abs(signed)*cfg.spacing_m**2
    bpi = float(PHI0/(2*areas_m2.max())/1.e-9)
    report = dict(graph_permutation_passed=True, frozen_face_hash_unchanged=array_hash(F)==cx['face_hash'],
                  all_four_junctions_passed=True, rectangle_shoelace_passed=True,
                  max_unwrapped_stokes_error_radians_per_nT=float(err),
                  max_cube_closure_error_radians_per_nT=float(np.max(np.abs(cube_flux))) if len(cube_flux) else 0.,
                  span_checks_passed=True, max_area_um2=float(areas_m2.max()*1.e12),
                  max_wire_length_um=float(lengths.max()*cfg.spacing_m*1.e6),
                  uncoupled_crossings_requiring_isolation=crossings,
                  first_original_face_pi_field_nT=bpi,
                  max_abs_bond_phase_per_nT=float(np.max(np.abs(a1))),
                  x_reference_grid=x0, y_reference_grid=y0)
    if verbose: print(json.dumps(report, indent=2))
    return dict(rows=rows, cols=cols, pos=pos, signed_area_grid=signed, length_grid=lengths,
                B=B, a_per_nT=a1,
                theta_per_nT=theta1, first_pi_nT=bpi, report=report)


@njit(cache=False)
def _area_energy(area, scale):
    """
    Dimensionless area cost.

    scale is fixed from the best initial layout's maximum area.

    x^8 strongly penalizes the largest faces but, unlike the previous
    theta/pi objective, does not explode simply because B was changed.
    """
    x = area / scale

    x2 = x * x
    x4 = x2 * x2

    return x2 + 8.0 * x4 * x4


@njit(cache=False)
def _swap_faces_area(
    rows,
    cols,
    pos,
    areas,
    F,
    ptr,
    ids,
    worst,
    area_scale,
    temp,
    moves,
    seed,
    greedy=False
):
    """
    Try row/column swaps.

    Only faces touching the two moved vertices are recomputed.

    ANNEALING:
        uses smooth normalized area energy.

    GREEDY POLISH:
        first tries to lower the largest affected face,
        then lowers the smooth area cost.
    """

    np.random.seed(seed)

    seen = np.zeros(len(F), dtype=np.int64)
    affected = np.empty(len(F), dtype=np.int64)
    trial_area = np.empty(len(F), dtype=np.int64)

    accepted = 0

    for move in range(moves):

        stamp = move + 1

        # ----------------------------------------------------
        # Choose whether to move row wires or column wires
        # ----------------------------------------------------

        isrow = np.random.random() < 0.5

        if isrow:
            order = rows
        else:
            order = cols

        n = len(order)

        if n < 2:
            continue

        # ----------------------------------------------------
        # 90% of moves specifically attack a bad/wide face
        # ----------------------------------------------------

        if len(worst) > 0 and np.random.random() < 0.90:

            f = worst[np.random.randint(len(worst))]

            # face format:
            #
            #     F[f] = [u1, u2, v1, v2]
            #
            # u1,u2 = row wires
            # v1,v2 = column wires

            off = 0 if isrow else 2

            # choose one side of the face
            ep = np.random.randint(2)

            i = pos[F[f, off + ep]]
            other = pos[F[f, off + 1 - ep]]

            r = np.random.random()

            # Usually pull one side toward the other side.
            if r < 0.60:

                width = max(
                    2,
                    abs(i - other) // 4
                )

                j = (
                    (i + other) // 2
                    + np.random.randint(-width, width + 1)
                )

                j = max(
                    0,
                    min(n - 1, j)
                )

            # Sometimes make a smaller local move.
            elif r < 0.85:

                width = max(
                    2,
                    n // 50
                )

                j = (
                    i
                    + np.random.randint(-width, width + 1)
                )

                j = max(
                    0,
                    min(n - 1, j)
                )

            # Occasionally make a completely global move.
            else:

                j = np.random.randint(n)

        # 10% completely random exploration
        else:

            i = np.random.randint(n)
            j = np.random.randint(n)

        if i == j:
            continue

        u = order[i]
        v = order[j]

        # ----------------------------------------------------
        # Find every face affected by moving u and v
        # ----------------------------------------------------

        count = 0

        for vertex in (u, v):

            for t in range(
                ptr[vertex],
                ptr[vertex + 1]
            ):

                f = ids[t]

                if seen[f] != stamp:

                    seen[f] = stamp
                    affected[count] = f
                    count += 1

        # ----------------------------------------------------
        # Temporarily swap positions
        # ----------------------------------------------------

        pos[u] = j
        pos[v] = i

        delta = 0.0

        old_local_max = 0
        new_local_max = 0

        # ----------------------------------------------------
        # Recalculate only affected face areas
        # ----------------------------------------------------

        for k in range(count):

            f = affected[k]
            q = F[f]

            olda = areas[f]

            newa = abs(
                (pos[q[1]] - pos[q[0]])
                *
                (pos[q[3]] - pos[q[2]])
            )

            trial_area[k] = newa

            if olda > old_local_max:
                old_local_max = olda

            if newa > new_local_max:
                new_local_max = newa

            delta += (
                _area_energy(newa, area_scale)
                -
                _area_energy(olda, area_scale)
            )

        if count == 0:

            pos[u] = i
            pos[v] = j

            continue

        # ====================================================
        # ACCEPT / REJECT
        # ====================================================

        if greedy:

            # During polishing:
            #
            # 1. reduce largest affected rectangle
            # 2. if tied, reduce total smooth area cost

            accept = (
                new_local_max < old_local_max
                or
                (
                    new_local_max == old_local_max
                    and delta < 0.0
                )
            )

        else:

            # Normalize by number of affected faces.
            #
            # This is important at larger R, since vertices can
            # participate in many faces.

            d = delta / count

            if d <= 0.0:

                accept = True

            elif temp > 0.0:

                accept = (
                    np.random.random()
                    <
                    np.exp(-d / temp)
                )

            else:

                accept = False

        # ----------------------------------------------------
        # Commit or restore swap
        # ----------------------------------------------------

        if accept:

            order[i] = v
            order[j] = u

            for k in range(count):

                areas[
                    affected[k]
                ] = trial_area[k]

            accepted += 1

        else:

            pos[u] = i
            pos[v] = j

    return accepted


def optimize_layout(
    cx,
    cfg,
    verbose=True
):
    """
    Field-independent area minimization.

    The actual optimization minimizes geometry only.

    The BEST layout is ranked lexicographically by

        1. maximum face area
        2. 99th-percentile face area
        3. mean face area

    Therefore the main goal is genuinely to make the WORST
    plaquette rectangle as small as possible.

    cfg.optimize_at_nT is used ONLY for reporting theta/pi.
    """

    cfg.validate()

    A = cx["A"]
    F = cx["F"]

    rng = np.random.default_rng(
        cfg.seed
    )

    # --------------------------------------------------------
    # Used ONLY to print equivalent theta/pi.
    #
    # The optimization itself never uses pi_area.
    # --------------------------------------------------------

    pi_area = (
        PHI0
        /
        (
            2.0
            * cfg.optimize_at_nT
            * 1.0e-9
            * cfg.spacing_m**2
        )
    )

    # ========================================================
    # GEOMETRY HELPERS
    # ========================================================

    def geometry(rows, cols):

        p = positions(
            cx,
            rows,
            cols
        )

        ar = np.abs(
            (
                p[F[:, 1]]
                -
                p[F[:, 0]]
            )
            *
            (
                p[F[:, 3]]
                -
                p[F[:, 2]]
            )
        ).astype(np.int64)

        return p, ar


    def key_from_area(ar):
        """
        True layout ranking.

        Primary objective = minimax area.
        """

        return (
            int(
                ar.max()
            ),

            float(
                np.quantile(
                    ar,
                    0.99
                )
            ),

            float(
                np.mean(ar)
            ),
        )


    # ========================================================
    # 4. INITIAL ORDERINGS
    # ========================================================

    rcm = reverse_cuthill_mckee(
        A,
        symmetric_mode=True
    )

    rcm_rows = rcm[
        cx["parity"][rcm] == 0
    ].astype(np.int64)

    rcm_cols = rcm[
        cx["parity"][rcm] == 1
    ].astype(np.int64)


    seeds = [

        # Original graph-ID ordering
        (
            cx["rows0"].copy(),
            cx["cols0"].copy()
        ),

        # RCM ordering
        (
            rcm_rows.copy(),
            rcm_cols.copy()
        ),

    ]


    # ========================================================
    # 5. MEDIAN / BARYCENTRIC REFINEMENT OF RCM
    # ========================================================

    rows = rcm_rows.copy()
    cols = rcm_cols.copy()

    for _ in range(30):

        p = positions(
            cx,
            rows,
            cols
        )

        score = np.array([
            np.median(
                p[cx["nbrs"][v]]
            )
            for v in rows
        ])

        rows = rows[
            np.argsort(
                score,
                kind="stable"
            )
        ]


        p = positions(
            cx,
            rows,
            cols
        )

        score = np.array([
            np.median(
                p[cx["nbrs"][v]]
            )
            for v in cols
        ])

        cols = cols[
            np.argsort(
                score,
                kind="stable"
            )
        ]


    seeds.append(
        (
            rows.copy(),
            cols.copy()
        )
    )


    # ========================================================
    # 6. SELECT BEST INITIAL GEOMETRY
    # ========================================================

    seed_states = []

    for rr, cc in seeds:

        pp, aa = geometry(
            rr,
            cc
        )

        seed_states.append(
            (
                key_from_area(aa),
                rr,
                cc,
                pp,
                aa
            )
        )


    seed_states.sort(
        key=lambda x: x[0]
    )


    best_key, br, bc, _, best_ar = (
        seed_states[0]
    )

    br = br.copy()
    bc = bc.copy()


    # ========================================================
    # 7. FIXED DIMENSIONLESS NORMALIZATION
    #
    # Initial best maximum area is scale = 1.
    #
    # This prevents the enormous r^6 problem that occurred at
    # R = 5.2.
    # ========================================================

    area_scale = max(
        1.0,
        float(
            best_ar.max()
        )
    )


    if verbose:

        print(
            "=" * 72
        )

        print(
            "FIELD-INDEPENDENT AREA OPTIMIZER"
        )

        print(
            "=" * 72
        )

        print(
            "Initial max area =",
            f"{best_key[0]:,.0f}",
            "grid^2"
        )

        print(
            f"Equivalent max theta/pi at "
            f"{cfg.optimize_at_nT:g} nT =",
            f"{best_key[0]/pi_area:.6f}"
        )

        print(
            "Area normalization =",
            f"{area_scale:,.1f}",
            "grid^2"
        )


    history = []


    # ========================================================
    # 8. ANNEALING TEMPERATURE
    #
    # Energy changes are normalized per affected face,
    # therefore these numbers remain sensible as R changes.
    # ========================================================

    T_START = 0.30
    T_END   = 1.0e-4


    # ========================================================
    # 9. MULTIPLE RESTARTS
    # ========================================================

    for restart in range(
        cfg.optimization_restarts
    ):

        # Always start from current global best.
        rows = br.copy()
        cols = bc.copy()


        # ----------------------------------------------------
        # Later restarts are small perturbations of best state
        # ----------------------------------------------------

        if restart > 0:

            npert = max(
                40,
                cx["n"] // 80
            )

            for _ in range(npert):

                if rng.random() < 0.5:
                    order = rows
                else:
                    order = cols

                i, j = rng.integers(
                    len(order),
                    size=2
                )

                order[i], order[j] = (
                    order[j],
                    order[i]
                )


        p, ar = geometry(
            rows,
            cols
        )


        # ====================================================
        # 10. SIMULATED ANNEALING
        # ====================================================

        for epoch in range(
            cfg.optimization_epochs
        ):

            frac = (
                epoch
                /
                max(
                    1,
                    cfg.optimization_epochs - 1
                )
            )

            temp = (
                T_START
                *
                (
                    T_END / T_START
                )**frac
            )


            # ------------------------------------------------
            # Target the largest 200 current plaquettes
            # ------------------------------------------------

            nworst = min(
                200,
                len(ar)
            )

            if nworst > 0:

                worst = np.argpartition(
                    ar,
                    len(ar) - nworst
                )[
                    -nworst:
                ].astype(
                    np.int64
                )

            else:

                worst = np.empty(
                    0,
                    dtype=np.int64
                )


            accepted = _swap_faces_area(

                rows,
                cols,
                p,
                ar,
                F,

                cx["vf_ptr"],
                cx["vf_ids"],

                worst,

                area_scale,
                temp,

                cfg.moves_per_epoch,

                int(
                    rng.integers(
                        2**31 - 1
                    )
                ),

                False
            )


            # ------------------------------------------------
            # Exact consistency check
            # ------------------------------------------------

            pc, ac = geometry(
                rows,
                cols
            )

            if (
                not np.array_equal(
                    p,
                    pc
                )
                or
                not np.array_equal(
                    ar,
                    ac
                )
            ):

                raise AssertionError(
                    "Incremental area bookkeeping drift."
                )


            # ------------------------------------------------
            # Save global minimax best
            # ------------------------------------------------

            current_key = key_from_area(
                ar
            )

            if current_key < best_key:

                best_key = current_key

                br = rows.copy()
                bc = cols.copy()


            history.append(
                dict(

                    restart=restart,

                    stage="anneal",

                    epoch=epoch,

                    n_above_pi=int(
                        np.sum(
                            ar >= pi_area
                        )
                    ),

                    max_phase_over_pi=float(
                        ar.max()
                        /
                        pi_area
                    ),

                    max_area_grid=int(
                        ar.max()
                    ),

                    p99_area_grid=float(
                        np.quantile(
                            ar,
                            0.99
                        )
                    ),

                    mean_area_grid=float(
                        np.mean(ar)
                    ),

                    best_max_area_grid=int(
                        best_key[0]
                    ),

                    best_max_phase_over_pi=float(
                        best_key[0]
                        /
                        pi_area
                    ),

                    acceptance=float(
                        accepted
                        /
                        cfg.moves_per_epoch
                    )
                )
            )


            if (
                verbose
                and
                (
                    epoch % 25 == 0
                    or
                    epoch
                    ==
                    cfg.optimization_epochs - 1
                )
            ):

                print(

                    f"Restart {restart+1}, "
                    f"epoch {epoch:3d} | "

                    f"current max theta/pi="
                    f"{ar.max()/pi_area:.4f} | "

                    f"best="
                    f"{best_key[0]/pi_area:.4f} | "

                    f"acc="
                    f"{accepted/cfg.moves_per_epoch:.3f}",

                    flush=True
                )


        # ====================================================
        # 11. GREEDY MINIMAX POLISH
        #
        # Start again from GLOBAL BEST layout.
        # ====================================================

        rows = br.copy()
        cols = bc.copy()

        p, ar = geometry(
            rows,
            cols
        )

        remaining = int(
            cfg.polish_moves
        )

        polish_epoch = 0


        while remaining > 0:

            moves = min(
                5000,
                remaining
            )

            remaining -= moves


            # Attack a slightly larger set of worst faces.
            nworst = min(
                250,
                len(ar)
            )

            worst = np.argpartition(
                ar,
                len(ar) - nworst
            )[
                -nworst:
            ].astype(
                np.int64
            )


            accepted = _swap_faces_area(

                rows,
                cols,
                p,
                ar,
                F,

                cx["vf_ptr"],
                cx["vf_ids"],

                worst,

                area_scale,

                0.0,

                moves,

                int(
                    rng.integers(
                        2**31 - 1
                    )
                ),

                True
            )


            pc, ac = geometry(
                rows,
                cols
            )

            if (
                not np.array_equal(
                    p,
                    pc
                )
                or
                not np.array_equal(
                    ar,
                    ac
                )
            ):

                raise AssertionError(
                    "Incremental area bookkeeping drift "
                    "during polish."
                )


            current_key = key_from_area(
                ar
            )

            if current_key < best_key:

                best_key = current_key

                br = rows.copy()
                bc = cols.copy()


            history.append(
                dict(

                    restart=restart,

                    stage="polish",

                    epoch=polish_epoch,

                    n_above_pi=int(
                        np.sum(
                            ar >= pi_area
                        )
                    ),

                    max_phase_over_pi=float(
                        ar.max()
                        /
                        pi_area
                    ),

                    max_area_grid=int(
                        ar.max()
                    ),

                    p99_area_grid=float(
                        np.quantile(
                            ar,
                            0.99
                        )
                    ),

                    mean_area_grid=float(
                        np.mean(ar)
                    ),

                    best_max_area_grid=int(
                        best_key[0]
                    ),

                    best_max_phase_over_pi=float(
                        best_key[0]
                        /
                        pi_area
                    ),

                    acceptance=float(
                        accepted
                        /
                        moves
                    )
                )
            )

            polish_epoch += 1


    # ========================================================
    # 12. FINAL REPORT
    # ========================================================

    if verbose:

        print()

        print(
            "=" * 72
        )

        print(
            "FINAL AREA-ONLY OPTIMUM"
        )

        print(
            "=" * 72
        )

        print(
            "max area =",
            f"{best_key[0]:,.0f}",
            "grid^2"
        )

        print(
            "99th percentile area =",
            f"{best_key[1]:,.2f}",
            "grid^2"
        )

        print(
            "mean area =",
            f"{best_key[2]:,.2f}",
            "grid^2"
        )

        print(
            f"max theta/pi at "
            f"{cfg.optimize_at_nT:g} nT =",
            f"{best_key[0]/pi_area:.6f}"
        )


    # ========================================================
    # 13. SAME OUTPUT FORMAT AS OLD NOTEBOOK
    # ========================================================

    before = audit_layout(
        cx,
        cx["rows0"],
        cx["cols0"],
        cfg,
        verbose=False
    )

    after = audit_layout(
        cx,
        br,
        bc,
        cfg,
        verbose=verbose
    )


    return (
        before,
        after,
        pd.DataFrame(history)
    )


def pin_weights(cx, mu):
    """Only onsite coefficients: bulk mass + omitted-neighbor Dirichlet penalty."""
    return float(mu)+(12-cx['deg']).astype(float)


def weighted_kernel(cx, edge_weights, pin_curvatures):
    """Real symmetric Hessian; changes both its diagonal and off-diagonal entries."""
    D=cx['D'].astype(float)
    K=(D.T@D.multiply(np.asarray(edge_weights)[:,None])+sp.diags(pin_curvatures)).tocsc()
    require_zero(K-K.T,'Hessian symmetry')
    if K.shape!=(cx['n'],cx['n']): raise AssertionError('Unexpected extra degree of freedom.')
    return K


def energy_gradient(cx, phi, a, pins):
    """E/J = sum_e[1-cos(D phi-a)] + sum_i p_i[1-cos(phi_i)]."""
    q=cx['D']@phi-a
    E=float(2*np.sum(np.sin(q/2)**2)+2*np.sum(pins*np.sin(phi/2)**2))
    g=np.asarray(cx['D'].T@np.sin(q)+pins*np.sin(phi)).ravel()
    return E,g


def smallest_eigenpair(K):
    """Smallest ALGEBRAIC eigenvalue, never the eigenvalue closest to zero."""
    if K.shape[0]<=12:
        vals,vecs=np.linalg.eigh(K.toarray()); lam,v=float(vals[0]),vecs[:,0]
    else:
        v0=np.random.default_rng(1907).normal(size=K.shape[0])
        vals,vecs=eigsh(K,k=1,which='SA',tol=2.e-9,maxiter=15000,v0=v0)
        lam,v=float(vals[0]),vecs[:,0]
    residual=float(np.linalg.norm(K@v-lam*v))
    return lam,residual,bool(lam>max(1.e-9,10*residual))


def _relax_one(cx, initial, a, pins, cfg):
    """L-BFGS followed by unregularized, line-searched Newton polishing."""
    opt=minimize(lambda x:energy_gradient(cx,x,a,pins),initial,jac=True,method='L-BFGS-B',
                 options=dict(maxiter=2000,gtol=2.e-9,ftol=2.e-15,maxls=40,maxcor=20))
    x=opt.x.copy()
    for _ in range(8):
        val,g=energy_gradient(cx,x,a,pins)
        if np.max(np.abs(g))<cfg.saddle_gradient_tolerance/5: break
        K=weighted_kernel(cx,np.cos(cx['D']@x-a),pins*np.cos(x))
        try: step=splu(K,permc_spec='MMD_AT_PLUS_A').solve(-g)
        except RuntimeError: break
        slope=float(g@step)
        if slope>=0: break
        alpha=1.
        while alpha>=2**-20:
            trial=x+alpha*step; newval,_=energy_gradient(cx,trial,a,pins)
            if newval<=val+1.e-4*alpha*slope+1.e-11: x=trial; break
            alpha/=2
        if alpha<2**-20: break
    E,g=energy_gradient(cx,x,a,pins)
    return x,E,float(np.max(np.abs(g)))


def make_spinwave(cx, layout, cfg, B_nT, mu, mode, warm=None, pinned_mean=None):
    """Construct one Gaussian. Unstable matrices are recorded but NEVER inverted.

    All stable pinned Gaussians can be fitted for comparison, but uncontrolled
    shifts are explicitly marked; a pretty fit cannot rescue a bad expansion.
    """
    a=float(B_nT)*layout['a_per_nT']; pins=pin_weights(cx,mu); D=cx['D']; n=cx['n']
    r=dict(B_nT=float(B_nT),mu=float(mu),mode=mode,status='not_run',stable=False,
           control_certified=False,max_face_phase_over_pi=float(np.max(np.abs(B_nT*layout['theta_per_nT']))/np.pi),
           fraction_faces_ge_pi=float(np.mean(np.abs(B_nT*layout['theta_per_nT'])>=np.pi)),
           max_abs_bond_phase=float(np.max(np.abs(a))))
    phi=None; K=None; lu=None
    if mode=='pinned_quadratic':
        w=np.cos(a); pc=pins; K=weighted_kernel(cx,w,pc)
        lam,er,stable=smallest_eigenpair(K)
        if stable:
            lu=splu(K,permc_spec='MMD_AT_PLUS_A')
            hvec=np.asarray(D.T@np.sin(a)).ravel(); phi=lu.solve(hvec)
            r['shift_equation_residual']=float(np.max(np.abs(K@phi-hvec)))
    elif mode=='relaxed_saddle':
        if B_nT==0:
            candidates=[(0.,np.zeros(n),0.)]
        else:
            rng=np.random.default_rng(cfg.seed+int(round(10000*B_nT))+int(round(1000*mu)))
            base=np.zeros(n) if warm is None else np.asarray(warm).copy()
            starts=[base]
            if cfg.saddle_starts>=2:
                starts.append(np.zeros(n) if pinned_mean is None else pinned_mean.copy())
            starts += [base+.2*rng.normal(size=n) for _ in range(max(0,cfg.saddle_starts-2))]
            candidates=[]
            for initial in starts:
                x,E,gmax=_relax_one(cx,initial,a,pins,cfg)
                if np.isfinite(E) and gmax<=cfg.saddle_gradient_tolerance:
                    candidates.append((E,x,gmax))
        r['converged_saddle_starts']=len(candidates)
        if not candidates:
            r['status']='saddle_not_converged'; return None,None,r
        candidates.sort(key=lambda z:z[0])
        r['candidate_energy_spread']=float(candidates[-1][0]-candidates[0][0])
        # Prefer the lowest-energy converged candidate that is a strict local minimum.
        for E,x,gmax in candidates:
            phi=x; w=np.cos(D@phi-a); pc=pins*np.cos(phi)
            K=weighted_kernel(cx,w,pc); lam,er,stable=smallest_eigenpair(K)
            if stable: break
    else: raise ValueError('Unknown spin-wave branch.')
    r.update(lambda_min=lam,eigen_residual=er,stable=stable,
             negative_edge_fraction=float(np.mean(w<0)),
             negative_onsite_fraction=float(np.mean(pc<0)))
    if not stable:
        r['status']='indefinite_Hessian' if lam < -max(1.e-9,10*er) else 'marginal_Hessian'
        return None,phi,r
    val,grad=energy_gradient(cx,phi,a,pins)
    max_pin=float(np.max(np.abs(phi[pins>0]))) if np.any(pins>0) else 0.
    max_edge=float(np.max(np.abs(D@phi)))
    mean_small=(max(max_pin,max_edge)<=cfg.small_phase_limit) if mode=='pinned_quadratic' else True
    thermal_bound=float(np.sqrt(2*cfg.temperature_over_J/lam))
    thermal_small=thermal_bound<=cfg.small_phase_limit
    r.update(status='ok',exact_energy_over_J=val,exact_gradient_inf=float(np.max(np.abs(grad))),
             max_abs_mean_at_pinned_sites=max_pin,max_abs_mean_edge_difference=max_edge,
             mean_expansion_small=mean_small,site_rms_upper_bound=float(np.sqrt(cfg.temperature_over_J/lam)),
             edge_rms_upper_bound=thermal_bound,thermal_smallness_certified=thermal_small,
             control_certified=bool(mean_small and thermal_small))
    return K,phi,r


def measure_covariance(K, p, cfg):
    """Selected columns of tau*K^{-1}; never form a dense N-by-N inverse."""
    lu=splu(K,permc_spec='MMD_AT_PLUS_A'); ns=len(p['source_ids']); n=K.shape[0]
    G=np.empty((len(p['ids']),ns)); maxres=0.; maxchange=0.
    for first in range(0,ns,16):
        last=min(ns,first+16); rhs=np.zeros((n,last-first))
        rhs[p['source_ids'][first:last],np.arange(last-first)]=1.
        sol=lu.solve(rhs); sol+=lu.solve(rhs-K@sol)
        G[:,first:last]=cfg.temperature_over_J*sol[p['ids']]
        maxres=max(maxres,float(np.max(np.abs(K@sol-rhs))))
        if first==0:
            tight=sol[:,:2]+lu.solve(rhs[:,:2]-K@sol[:,:2])
            relative=np.max(np.abs(tight[p['ids']]-sol[p['ids'],:2]) /
                            np.maximum(np.abs(tight[p['ids']]),1.e-300))
            maxchange=max(maxchange,float(relative))
    block=G[p['source_positions']]
    reciprocity=float(np.max(np.abs(block-block.T))/max(np.max(np.abs(block)),1.e-300))
    if not np.all(np.isfinite(G)) or maxres>1.e-9 or reciprocity>1.e-8:
        raise RuntimeError('Covariance solve failed finiteness/residual/reciprocity checks.')
    numerical=dict(linear_residual=maxres,reciprocity_error=reciprocity,
                  pair_refinement_relative_change=maxchange,pair_accuracy_warning=maxchange>1.e-4)
    if SAVE_ALL_CORRELATORS:
        numerical['all_correlators_file']=retain_computed_covariance(K,G,p,cfg)
    return G,numerical


def _nonnegative_array(values, name):
    result = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(result)) or np.any(result < 0):
        raise ValueError(f'{name} must be finite and nonnegative in this implementation.')
    return result

def f_lattice_series(X, order, h_geom=HYPERBOLIC_H):
    """Spherical-average f(X) truncated THROUGH h_geom**(2*order).

    F_X(r) = sum_{n>=0} c_n(X) r**(2*n), c_0=1, c_{-1}=0.
    The radial H^3 eigenvalue equation gives
      c_{n+1} = [2(X+2n^2)c_n -(n-1)(2n-3)c_{n-1}]
                / [(n+1)(2n+3)].
    f_N = (3/2) sum_{n=1}^{N+1} c_n h_geom**(2*n-2).

    At order >=2 these are the ISOTROPIC terms, not the complete
    icosahedral adjacency expansion: anisotropy also starts at h^4 in f.
    This function is deliberately independent of correlator data and B.
    """
    x = _nonnegative_array(X, 'X')
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError('order must be a nonnegative integer.')
    if not np.isfinite(h_geom) or not 0 < h_geom < 1:
        raise ValueError('h_geom must lie strictly between zero and one.')
    previous = np.zeros_like(x)  # c_{-1}
    current = np.ones_like(x)   # c_0
    total = np.zeros_like(x)
    h_power = 1.0
    for n in range(int(order) + 1):
        following = (2.0 * (x + 2.0*n*n) * current
                     - (n-1.0)*(2.0*n-3.0)*previous) / ((n+1.0)*(2.0*n+3.0))
        total = total + 1.5 * following * h_power
        previous, current = current, following
        h_power *= h_geom*h_geom
    return float(total) if total.ndim == 0 else total

def f_spherical_sum(X, h_geom=HYPERBOLIC_H):
    """All-orders spherical-average reference; NOT an exact lattice dispersion.

    With a=2*atanh(h_geom), k=sqrt(1+X):
      f=(3/(2h_geom^2)) [sinh(k*a)/(k*sinh(a))-1].
    The expression below evaluates this stably near X=0, without subtracting
    two nearly equal sinh ratios. Only X>=0 is needed for the supplied masses.
    """
    x = _nonnegative_array(X, 'X')
    if not np.isfinite(h_geom) or not 0 < h_geom < 1:
        raise ValueError('h_geom must lie strictly between zero and one.')
    a = 2.0 * np.arctanh(h_geom)
    dk = x / (np.sqrt(1.0 + x) + 1.0)  # sqrt(1+X)-1, without cancellation
    q = np.exp(-2.0*a)
    log_ratio = (dk*a - np.log1p(dk)
                 + np.log1p(q * (-np.expm1(-2.0*dk*a)) / (-np.expm1(-2.0*a))))
    answer = 1.5 / (h_geom*h_geom) * np.expm1(log_ratio)
    return float(answer) if answer.ndim == 0 else answer

def delta_fixed_geometry(mu, order=0):
    """Solve f_order(Delta*(Delta-2)) = mu/(8*h_geom^2), Delta>=2.

    order=None selects the all-orders SPHERICAL-AVERAGE reference.
    This is a bracketed scalar root solve, NOT a regression or mass calibration.
    No measured exponent, field-dependent scale, fitted dimension, or fitted
    curvature radius enters this calculation.
    """
    mass = _nonnegative_array(mu, 'mu')
    normalized = mass / MASS_NORMALIZATION
    if order == 0:
        delta = 1.0 + np.sqrt(1.0 + normalized)
        return float(delta) if delta.ndim == 0 else delta
    if order is not None:
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
            raise ValueError('order must be a nonnegative integer, or None for the spherical sum.')
    function = f_spherical_sum if order is None else lambda x: f_lattice_series(x, order)
    result = np.empty(normalized.size, dtype=float)
    for i, target in enumerate(normalized.ravel()):
        if target == 0:
            result[i] = 2.0
            continue
        high = max(1.0, float(target))
        for _ in range(64):
            if function(high) >= target:
                break
            high *= 2.0
        else:
            raise RuntimeError('Could not bracket the positive-X theoretical root.')
        root = brentq(lambda x: function(x)-target, 0.0, high,
                      xtol=1.e-13, rtol=1.e-13, maxiter=200)
        result[i] = 1.0 + np.sqrt(1.0 + root)
    result = result.reshape(mass.shape)
    return float(result) if result.ndim == 0 else result


def uniform_source_positions(directions, reference_positions, probe_rho):
    """Match equal-area Fibonacci directions to distinct vertices, with fixed radial counts.

    The reference sample supplies ONLY the count in each radial layer. Its angles
    are not used. First assign each ideal direction a radial layer using a
    minimum-cost assignment with the required layer quotas; then assign distinct
    vertices within those layers. All costs depend only on spherical geometry,
    never on correlators or agreement with an analytic curve. Rounding rho to
    seven decimals groups numerically equal lattice radii, not different layers.
    """
    directions = np.asarray(directions, float)
    reference_positions = np.asarray(reference_positions, int)
    n = len(reference_positions)
    if directions.shape != (len(probe_rho), 3) or len(np.unique(reference_positions)) != n:
        raise ValueError('Require distinct reference positions and one unit direction per target.')
    i = np.arange(n, dtype=float)
    z = 1.0 - 2.0 * (i + 0.5) / n
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    ideal = np.column_stack((np.sqrt(1-z*z)*np.cos(phi),
                             np.sqrt(1-z*z)*np.sin(phi), z))
    cost = np.maximum(0.0, 1.0 - ideal @ directions.T)
    _, layer = np.unique(np.round(np.asarray(probe_rho, float), 7), return_inverse=True)
    slots = layer[reference_positions]
    minimum = np.column_stack([cost[:, layer == k].min(axis=1)
                               for k in range(int(layer.max())+1)])
    row, slot = linear_sum_assignment(minimum[:, slots])
    assigned_layer = np.empty(n, int)
    assigned_layer[row] = slots[slot]
    # Fixed layer assignments decouple the distinct-vertex problem by layer.
    # Solving the smaller blocks avoids a mostly infinite N-by-shell matrix.
    vertex = np.empty(n, int)
    for k in np.unique(assigned_layer):
        source_rows = np.flatnonzero(assigned_layer == k)
        candidates = np.flatnonzero(layer == k)
        row, col = linear_sum_assignment(cost[np.ix_(source_rows, candidates)])
        vertex[source_rows[row]] = candidates[col]
    selected = np.sort(vertex)
    if not np.array_equal(np.sort(layer[selected]), np.sort(slots)):
        raise RuntimeError('Uniform selection changed the radial-layer counts.')
    return selected


def make_unbinned_probes(cx, cfg, n_sources=64, shell_width=None):
    """All shell targets, a fixed limited source subset; no jackknife fields."""
    width = float(cfg.outer_shell_width if shell_width is None else shell_width)
    R = float(cfg.R)
    if not np.isfinite(width) or not 0 < width < R:
        raise ValueError("Require 0 < shell_width < R.")
    if not np.isclose(cx["ball"].radius, R, rtol=0, atol=1e-10):
        raise ValueError("cfg.R does not match the already-constructed graph.")
    if isinstance(n_sources, bool) or int(n_sources) != n_sources or n_sources < 2:
        raise ValueError("n_sources must be an integer >= 2.")
    rho, X = np.asarray(cx["ball"].rho), np.asarray(cx["X"])
    ids = np.flatnonzero((rho >= R-width) & (rho <= R) & (rho > 0))
    if len(ids) < n_sources:
        raise ValueError(f"Only {len(ids)} shell sites for {n_sources} requested sources.")
    # Same ordering and source seed as the original make_probes.
    xyz = np.round(X[ids, 1:], 8)
    ids = ids[np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))]
    rng = np.random.default_rng(cfg.seed + 100)
    srcpos = np.sort(rng.choice(len(ids), int(n_sources), replace=False))
    directions = X[ids, 1:] / np.linalg.norm(X[ids, 1:], axis=1)[:, None]
    if cfg.source_selection == 'uniform':
        srcpos = uniform_source_positions(directions, srcpos, rho[ids])
    elif cfg.source_selection == 'uniform-matched-2048':
        if int(n_sources) not in (512,1024,2048):
            raise ValueError('The matched-2048 design supports 512, 1024 or 2048 sources.')
        # Rebuild the common radial quotas used in the latest convergence test.
        reference = np.sort(np.random.default_rng(cfg.seed+100).choice(len(ids),64,replace=False))
        radii, layer = np.unique(np.round(rho[ids],7),return_inverse=True)
        desired = np.bincount(layer[reference],minlength=len(radii))*8
        capacity = np.bincount(layer,minlength=len(radii))//4
        quota = np.minimum(desired,capacity)
        for k in np.flatnonzero(desired>quota):
            missing=int(desired[k]-quota[k])
            for target in np.argsort(np.abs(radii-radii[k]),kind='stable'):
                amount=min(missing,int(capacity[target]-quota[target]))
                if amount<=0:continue
                quota[target]+=amount;missing-=amount
                if not missing:break
            if missing:raise ValueError('Insufficient radial-layer capacity.')
        quota *= int(n_sources)//512
        slots=np.sort(np.concatenate([np.flatnonzero(layer==k)[:int(q)] for k,q in enumerate(quota)]))
        srcpos=uniform_source_positions(directions,slots,rho[ids])
    src = ids[srcpos]
    # Direct norm is more accurate than sqrt(2-2*dot) for small chords.
    chord = np.linalg.norm(directions[:, None, :] - directions[srcpos][None, :, :], axis=2)
    chord = np.minimum(chord, 2.0)  # Roundoff protection, not a distance cut.
    logeps = np.log(4.0) - rho[ids, None] - rho[src][None, :]
    return dict(ids=ids, source_ids=src, source_positions=srcpos,
                chord=chord, logeps=logeps, band=(R-width, R),
                probe_rho=rho[ids], source_rho=rho[src])

def fit_unbinned_line(G, p):
    """Fit log(G_ij) = intercept - Delta*x_ij over ALL off-diagonal pairs.

    x_ij = 2*log(chord_ij) - log(epsilon_i*epsilon_j).
    Every off-diagonal target/source entry gets equal weight. Reciprocal
    entries are both kept when both vertices are sources. No distance cut.
    Reject the whole fit on nonpositive/nonfinite data; never take abs(G).
    """
    G = np.asarray(G, dtype=float)
    if G.shape != p["chord"].shape or G.shape != p["logeps"].shape:
        raise ValueError("Covariance and probe geometries have inconsistent shapes.")
    offdiag = p["ids"][:, None] != p["source_ids"][None, :]
    chord, g = p["chord"][offdiag], G[offdiag]
    logeps = p["logeps"][offdiag]
    if len(g) < 3:
        raise ValueError("Need at least three non-self pairs.")
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(chord))
            and np.all(np.isfinite(logeps))):
        raise ValueError("Nonfinite pair data: not silently discarded.")
    if np.any(chord <= 0):
        raise ValueError("Distinct vertices share a zero chord; log-distance fit is undefined.")
    if np.any(g <= 0):
        raise ValueError(f"{np.count_nonzero(g <= 0)}/{len(g)} non-self G_ij <= 0; "
                         "the all-points log fit is undefined (no abs or sign filtering).")
    x = 2.0*np.log(chord) - logeps
    y = np.log(g)
    if np.ptp(x) == 0:
        raise ValueError("All x values coincide: slope is undefined.")
    line = linregress(x, y)
    yfit = line.intercept + line.slope*x
    residual = y-yfit
    stats = dict(Delta=float(-line.slope), Delta_stderr=float(line.stderr),
                 log_amplitude=float(line.intercept),
                 intercept_stderr=float(line.intercept_stderr),
                 r_squared=float(line.rvalue**2), n_pairs=int(len(g)),
                 residual_sd_log=float(np.sqrt(np.sum(residual**2)/(len(g)-2))),
                 rms_log=float(np.sqrt(np.mean(residual**2))),
                 chord_min=float(chord.min()), chord_max=float(chord.max()))
    return dict(stats=stats, x=x, logG=y, fitted_logG=yfit,
                residual=residual, chord=chord)



@dataclass
class MagneticScanConfig:
    step_nT: float = 0.5
    max_field_nT: float = 25.0
    transition_tolerance_nT: float = 0.001
    save_every_covariance: bool = False

    def validate(self):
        values = (self.step_nT, self.max_field_nT, self.transition_tolerance_nT)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError('Scan step, safety ceiling and transition tolerance must be positive and finite.')
        if self.transition_tolerance_nT >= self.step_nT:
            raise ValueError('Transition tolerance must be smaller than the coarse scan step.')
        return self


def signed_pair_report(G, p):
    """Count and identify signs before doing any logarithms; exclude only self-pairs."""
    if np.shape(G) != np.shape(p['chord']):
        raise ValueError('Covariance shape does not match probe geometry.')
    offdiag = p['ids'][:, None] != p['source_ids'][None, :]
    ii, jj = np.nonzero(offdiag)
    g = np.asarray(G)[offdiag]
    finite = np.isfinite(g)
    r = dict(n_pairs=len(g), negative_pairs=int(np.count_nonzero(g < 0)),
             zero_pairs=int(np.count_nonzero(g == 0)),
             nonpositive_pairs=int(np.count_nonzero(g <= 0)),
             nonfinite_pairs=int(np.count_nonzero(~finite)),
             negative_fraction=float(np.mean(g < 0)),
             min_G=float(np.min(g)) if finite.all() else np.nan,
             max_G=float(np.max(g)) if finite.all() else np.nan)
    if finite.all():
        k = int(np.argmin(g))
        r.update(min_target_id=int(p['ids'][ii[k]]),
                 min_source_id=int(p['source_ids'][jj[k]]),
                 min_pair_chord=float(p['chord'][ii[k], jj[k]]))
    bad = offdiag & ((G <= 0) | ~np.isfinite(G))
    i, j = np.nonzero(bad)
    entries = pd.DataFrame(dict(target_id=p['ids'][i], source_id=p['source_ids'][j],
                                chord=p['chord'][i, j], G=G[i, j]))
    return r, entries


def run_magnetic_scan(cx, layout, cfg, scan=None, *, show=True, make_plots=True):
    """Increase B from zero separately for each mass, then refine first failure.

    An entire logarithmic fit becomes undefined if ANY measured off-diagonal
    entry is nonpositive. Every such signed entry is exported, including all
    transition-refinement cases. An unstable Hessian is a different stop reason.
    Only the selected target/source block is tested, not every entry of K^-1.
    """
    scan = (scan or MagneticScanConfig()).validate()
    cfg.validate()
    if not np.isfinite(cfg.R) or not np.isfinite(cfg.outer_shell_width):
        raise ValueError('Radius and shell width must be finite.')
    masses = np.asarray(cfg.masses_mu, float)
    if len(np.unique(masses)) != len(masses):
        raise ValueError('Duplicate masses are not allowed.')
    if scan.max_field_nT > cfg.optimize_at_nT:
        raise ValueError('Set cfg.optimize_at_nT >= the scan safety ceiling.')
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/'signed_cases').mkdir(exist_ok=True)
    (out/'endpoints').mkdir(exist_ok=True)
    p = make_unbinned_probes(cx, cfg, cfg.n_sources, cfg.outer_shell_width)
    np.savez_compressed(out/'probes.npz', **p)
    signature = array_hash(cx['A'].indptr, cx['A'].indices, cx['X'],
                           layout['a_per_nT'], p['ids'], p['source_ids'])
    write_json(out/'scan_configuration.json', dict(
        model=asdict(cfg), scan=asdict(scan), graph_layout_probes_sha256=signature,
        targets=len(p['ids']), sources=len(p['source_ids']),
        mode='pinned_quadratic', connection='Original notebook discrete Coulomb redistribution',
        covariance='G=(T/J)*K^{-1}; connected real phase covariance',
        sign_policy='Keep signed G. Export ALL nonpositive entries. Reject whole logarithmic fit.',
        stop_policy='First sampled nonpositive case per mass, or loss of Hessian stability; bisect bracket.',
        scope='All non-self entries in the fixed selected target/source block, not the full inverse',
        threshold_scope='First detected bracket; finite sampling cannot rule out an earlier narrow sign excursion.',
        ratio='(Delta_measured(B)-Delta_measured(0))/Delta_measured(0)',
        theory='Zero-field order h^2: X+h^2*X*(X+2)/5=mu/(8*h^2); X=Delta*(Delta-2)',
        uncertainty='OLS slope SE is descriptive only. No independent-error propagation for the ratio.',
        shell_policy='Use requested width 1.05 by default; no shell tuning against finite-field data.'))
    print(f"R={cfg.R:g}; shell=[{cfg.R-cfg.outer_shell_width:g}, {cfg.R:g}]; "
          f"{len(p['ids']):,} targets x {len(p['source_ids'])} fixed sources.", flush=True)
    records, thresholds = [], []
    case_counter = 0

    def persist():
        pd.DataFrame(records).sort_values(['mu', 'B_nT']).to_csv(out/'scan.csv', index=False)
        if thresholds:
            pd.DataFrame(thresholds).to_csv(out/'thresholds.csv', index=False)

    def evaluate(b, mu, stage):
        nonlocal case_counter
        case_counter += 1
        tag = f'case_{case_counter:04d}_mu{mu:g}_B{b:.9f}'
        row = dict(case_id=case_counter, B_nT=float(b), mu=float(mu), stage=stage,
                   status='not_run', Delta=np.nan, Delta_stderr=np.nan,
                   relative_delta_change=np.nan, covariance_file='', nonpositive_file='')
        K, mean, report = make_spinwave(cx, layout, cfg, float(b), float(mu), 'pinned_quadratic')
        row.update(report)
        G = None
        if K is None or not report['stable']:
            row['status'] = report['status']
        else:
            G, numerical = measure_covariance(K, p, cfg)
            row.update(numerical)
            signs, bad = signed_pair_report(G, p)
            row.update(signs)
            if row['nonfinite_pairs']:
                row['status'] = 'nonfinite_correlator'
            elif row['nonpositive_pairs']:
                row['status'] = 'nonpositive_correlator'
            else:
                row.update(fit_unbinned_line(G, p)['stats'])
                row['status'] = 'ok'
            if len(bad):
                bad.insert(0, 'mu', float(mu)); bad.insert(0, 'B_nT', float(b))
                filename = 'signed_cases/'+tag+'_nonpositive.csv.gz'
                bad.to_csv(out/filename, index=False, compression='gzip')
                row['nonpositive_file'] = filename
            if scan.save_every_covariance or b == 0 or row['status'] != 'ok':
                filename = 'signed_cases/'+tag+'_G.npz'
                np.savez_compressed(out/filename, G=G, B_nT=b, mu=mu,
                                    target_ids=p['ids'], source_ids=p['source_ids'])
                row['covariance_file'] = filename
        records.append(row)
        persist()
        value = f"Delta={row['Delta']:.7f}" if row['status']=='ok' else row['status']
        print(f"mu={mu:g}, B={b:.6f} nT: {value}; "
              f"min G={row.get('min_G', np.nan):.6e}; "
              f"negative={row.get('negative_pairs', 'not evaluated')}", flush=True)
        return row, G

    with threadpool_limits(limits=1):
        for mu in masses:
            baseline, G0 = evaluate(0., mu, 'baseline')
            if baseline['status'] != 'ok' or not baseline['Delta'] > 0:
                raise RuntimeError(f'Cannot normalize mass {mu}: zero-field all-points fit is invalid.')
            delta0 = baseline['Delta']
            lo_row, lo_G = baseline, G0
            hi_row = hi_G = None
            count = int(np.ceil(scan.max_field_nT/scan.step_nT))
            for k in range(1, count+1):
                b = min(k*scan.step_nT, scan.max_field_nT)
                current, G = evaluate(b, mu, 'coarse')
                if current['status'] != 'ok':
                    hi_row, hi_G = current, G
                    break
                lo_row, lo_G = current, G
            coarse_lo = float(lo_row['B_nT'])
            coarse_hi = float(hi_row['B_nT']) if hi_row is not None else np.nan
            if hi_row is not None:
                while hi_row['B_nT']-lo_row['B_nT'] > scan.transition_tolerance_nT:
                    mid = (lo_row['B_nT']+hi_row['B_nT'])/2
                    current, G = evaluate(mid, mu, 'refinement')
                    if current['status'] == 'ok':
                        lo_row, lo_G = current, G
                    else:
                        hi_row, hi_G = current, G
            for row in records:
                if row['mu'] == mu:
                    row['Delta0'] = delta0
                    if row['status'] == 'ok':
                        row['relative_delta_change'] = (row['Delta']-delta0)/delta0
            np.savez_compressed(out/'endpoints'/f'mu{mu:g}_last_positive.npz',
                                G=lo_G, B_nT=lo_row['B_nT'], mu=mu,
                                target_ids=p['ids'], source_ids=p['source_ids'])
            if hi_G is not None:
                np.savez_compressed(out/'endpoints'/f'mu{mu:g}_first_failure.npz',
                                    G=hi_G, B_nT=hi_row['B_nT'], mu=mu,
                                    target_ids=p['ids'], source_ids=p['source_ids'])
            threshold = dict(mu=float(mu), Delta0=delta0,
                Delta0_stderr=baseline['Delta_stderr'],
                Delta_h2=float(delta_fixed_geometry(mu, order=1)),
                coarse_positive_nT=coarse_lo, coarse_failure_nT=coarse_hi,
                last_positive_nT=float(lo_row['B_nT']),
                first_failure_nT=float(hi_row['B_nT']) if hi_row else np.nan,
                bracket_width_nT=float(hi_row['B_nT']-lo_row['B_nT']) if hi_row else np.nan,
                stop_reason=hi_row['status'] if hi_row else 'ceiling_reached_no_failure',
                first_failure_negative_pairs=hi_row.get('negative_pairs', np.nan) if hi_row else 0,
                first_failure_zero_pairs=hi_row.get('zero_pairs', np.nan) if hi_row else 0,
                first_failure_min_G=hi_row.get('min_G', np.nan) if hi_row else np.nan,
                first_failure_target_id=hi_row.get('min_target_id', np.nan) if hi_row else np.nan,
                first_failure_source_id=hi_row.get('min_source_id', np.nan) if hi_row else np.nan,
                first_failure_control_certified=hi_row.get('control_certified', False) if hi_row else False)
            threshold['Delta0_relative_error_h2'] = (delta0-threshold['Delta_h2'])/threshold['Delta_h2']
            thresholds.append(threshold)
            persist()
            print(f"Mass {mu:g}: {threshold['stop_reason']}; bracket "
                  f"[{threshold['last_positive_nT']:.6f}, {threshold['first_failure_nT']:.6f}] nT.\n",
                  flush=True)
    dims = pd.DataFrame(records).sort_values(['mu','B_nT']).reset_index(drop=True)
    limits = pd.DataFrame(thresholds)
    write_json(out/'thresholds.json', thresholds)
    result = dict(dimensions=dims, thresholds=limits, probes=p, output_dir=str(out))
    if make_plots:
        raise ValueError('Use the complete pipeline to draw the three requested figures.')
    return result


"""Delete one source column, keeping the target set and the full signed-fit domain fixed."""
import numpy as np


def jackknife_stderr(replicates,axis=-1):
    values=np.asarray(replicates,float)
    n=values.shape[axis]
    if n<2 or np.any(~np.isfinite(values)):
        raise ValueError('Need at least two finite source-deletion replicates.')
    centered=values-np.mean(values,axis=axis,keepdims=True)
    return np.sqrt((n-1)/n*np.sum(centered**2,axis=axis))


def source_jackknife_fit(G,p):
    """OLS full estimate and source-deletion estimates from column sufficient statistics.

    A replicate omits one source column, not that vertex's target row. A failed
    full-data sign check cannot be rescued by deleting its offending source.
    """
    G=np.asarray(G,float)
    off=p['ids'][:,None]!=p['source_ids'][None,:]
    if G.shape!=p['chord'].shape or G.shape!=p['logeps'].shape:
        raise ValueError('Covariance and geometry shapes differ.')
    if np.any(~np.isfinite(G[off])) or np.any(G[off]<=0):
        raise ValueError('Full signed block has nonpositive/nonfinite entries; no logarithmic jackknife fit.')
    if G.shape[1]<3: raise ValueError('At least three sources are needed for delete-one-source OLS.')
    x=np.zeros_like(G);y=np.zeros_like(G)
    x[off]=2*np.log(p['chord'][off])-p['logeps'][off]
    y[off]=np.log(G[off])
    # Center once to avoid cancellation in the full and delete-one regressions.
    x[off]-=np.mean(x[off]);y[off]-=np.mean(y[off])
    n=off.sum(axis=0).astype(float)
    sx=x.sum(axis=0);sy=y.sum(axis=0)
    sxx=np.sum(x*x,axis=0);sxy=np.sum(x*y,axis=0)
    def delta(nn,xx,yy,xx2,xy):
        denominator=xx2-xx*xx/nn
        if np.any(nn<3) or np.any(denominator<=0):raise ValueError('Degenerate source-deletion regression.')
        return -(xy-xx*yy/nn)/denominator
    full=float(delta(n.sum(),sx.sum(),sy.sum(),sxx.sum(),sxy.sum()))
    replicas=delta(n.sum()-n,sx.sum()-sx,sy.sum()-sy,sxx.sum()-sxx,sxy.sum()-sxy)
    return dict(Delta=full,Delta_jackknife_stderr=float(jackknife_stderr(replicas)),
                Delta_jackknife_bias=float((len(replicas)-1)*(np.mean(replicas)-full)),
                Delta_leave_one_source_out=replicas,n_sources=len(replicas))


def paired_ratio_replicates(delta_replicates,baseline_replicates):
    a=np.asarray(delta_replicates,float);b=np.asarray(baseline_replicates,float)
    if a.shape!=b.shape or np.any(b<=0):raise ValueError('Matched sources and positive baseline exponents are required.')
    return (a-b)/b


def paired_rms_replicates(ratio_replicates):
    values=np.asarray(ratio_replicates,float)
    if values.ndim!=2 or np.any(~np.isfinite(values)):
        raise ValueError('RMS needs the same complete mass-by-source block in every replicate.')
    return np.sqrt(np.mean(values**2,axis=0))


"""Fill a common field grid for the same eight masses without changing signs."""


def complete_field_grid(cx, layout, cfg, result, *, step_nT=.25):
    out=Path(result['output_dir'])
    base=result['dimensions'].copy()
    limits=result['thresholds']
    p=result['probes']
    good=base.status=='ok'
    base.loc[good,'relative_delta_change']=(base.loc[good,'Delta']-base.loc[good,'Delta0'])/base.loc[good,'Delta0']
    shared_last=float(limits.last_positive_nT.min())
    ceiling=float(np.ceil(limits.first_failure_nT.max()/step_nT)*step_nT)
    fields=np.unique(np.r_[np.arange(0.,ceiling+step_nT/2,step_nT),shared_last])
    signature=array_hash(cx['A'].indptr,cx['A'].indices,cx['X'],layout['a_per_nT'],p['ids'],p['source_ids'])
    cached=out/'publication_supplement.csv'
    cache_meta=out/'publication_supplement_configuration.json'
    expected=dict(model=jsonable(asdict(cfg)),signature=signature,step_nT=step_nT,
                  fields_nT=fields.tolist(),ratio='(Delta(B)-Delta(0))/Delta(0)')
    rows=[]
    if cached.exists() and cache_meta.exists():
        if json.loads(cache_meta.read_text())!=expected:
            raise ValueError('Supplement settings differ; choose a separate output directory.')
        rows=pd.read_csv(cached).to_dict(orient='records')
    write_json(cache_meta,expected)
    existing=pd.concat([base,pd.DataFrame(rows)],ignore_index=True)
    with threadpool_limits(limits=1):
        for _,t in limits.iterrows():
            for b in fields:
                if b>t.last_positive_nT+1.e-12: continue
                if np.any((existing.mu==t.mu)&np.isclose(existing.B_nT,b,rtol=0,atol=1.e-12)): continue
                K,mean,report=make_spinwave(cx,layout,cfg,float(b),float(t.mu),'pinned_quadratic')
                row=dict(B_nT=float(b),mu=float(t.mu),stage='common_grid',Delta0=float(t.Delta0),
                         Delta=np.nan,Delta_stderr=np.nan,relative_delta_change=np.nan)
                row.update(report)
                if K is None or not report['stable']:
                    raise RuntimeError('Unexpected unstable matrix below saved last-positive endpoint.')
                G,numerical=measure_covariance(K,p,cfg)
                signs,bad=signed_pair_report(G,p)
                row.update(numerical);row.update(signs)
                if len(bad):
                    tag=f'common_grid_mu{t.mu:g}_B{b:.9f}'
                    bad.insert(0,'mu',t.mu);bad.insert(0,'B_nT',b)
                    bad.to_csv(out/(tag+'_nonpositive.csv.gz'),index=False,compression='gzip')
                    np.savez_compressed(out/(tag+'_G.npz'),G=G,target_ids=p['ids'],source_ids=p['source_ids'])
                    raise RuntimeError('An earlier nonpositive case was found; its signed values were exported.')
                row.update(fit_unbinned_line(G,p)['stats'],status='ok')
                row['relative_delta_change']=(row['Delta']-row['Delta0'])/row['Delta0']
                rows.append(row)
                pd.DataFrame(rows).to_csv(cached,index=False)
                print(f"Common grid: m^2/J={t.mu:g}, B={b:.6f}, relative change={row['relative_delta_change']:.7f}",flush=True)
    result['dimensions']=pd.concat([base,pd.DataFrame(rows)],ignore_index=True).sort_values(['mu','B_nT']).reset_index(drop=True)
    result['plot_fields_nT']=fields
    result['dimensions'].rename(columns={'mu':'m_squared_over_J'}).to_csv(out/'field_scan_dimensions.csv',index=False)
    return result


def complete_zero_field_scan(cx,layout,cfg,result,*,masses_squared_over_J=None):
    """Extend only the B=0 comparison through m^2/J=4 using the same signed fit."""
    masses=np.linspace(0.,4.,17) if masses_squared_over_J is None else np.asarray(masses_squared_over_J,float)
    out=Path(result['output_dir'])
    expected=dict(model=jsonable(asdict(cfg)),masses_squared_over_J=masses.tolist(),
        signature=array_hash(cx['A'].indptr,cx['A'].indices,cx['X'],layout['a_per_nT'],
                             result['probes']['ids'],result['probes']['source_ids']))
    file=out/'zero_field_extended.csv';meta=out/'zero_field_extended_configuration.json'
    rows=[]
    if file.exists() and meta.exists():
        if json.loads(meta.read_text())!=expected:
            raise ValueError('Extended zero-field settings differ; use a separate output directory.')
        rows=pd.read_csv(file).to_dict(orient='records')
    write_json(meta,expected)
    baseline=result['dimensions'][result['dimensions'].B_nT==0]
    with threadpool_limits(limits=1):
        for mass in masses:
            if any(np.isclose(row['m_squared_over_J'],mass,rtol=0,atol=1.e-12) for row in rows):continue
            q=baseline[np.isclose(baseline.mu,mass,rtol=0,atol=1.e-12)]
            if len(q)==1:
                r=q.iloc[0]
                row=dict(m_squared_over_J=float(mass),Delta=float(r.Delta),Delta_OLS_stderr=float(r.Delta_stderr),
                    status=r.status,n_pairs=int(r.n_pairs),negative_pairs=int(r.negative_pairs),
                    zero_pairs=int(r.zero_pairs),min_G=float(r.min_G),lambda_min=float(r.lambda_min),
                    control_certified=bool(r.control_certified))
            else:
                K,mean,report=make_spinwave(cx,layout,cfg,0.,float(mass),'pinned_quadratic')
                if K is None or not report['stable']:raise RuntimeError('Unstable extended zero-field case.')
                G,numerical=measure_covariance(K,result['probes'],cfg)
                signs,bad=signed_pair_report(G,result['probes'])
                if len(bad):
                    bad.insert(0,'m_squared_over_J',mass);bad.insert(0,'B_nT',0.)
                    bad.to_csv(out/f'zero_field_m2overJ{mass:g}_nonpositive.csv.gz',index=False,compression='gzip')
                    np.savez_compressed(out/f'zero_field_m2overJ{mass:g}_G.npz',G=G)
                    raise RuntimeError('Nonpositive zero-field entries exported; all-points log fit undefined.')
                fit=fit_unbinned_line(G,result['probes'])['stats']
                row=dict(m_squared_over_J=float(mass),Delta=fit['Delta'],Delta_OLS_stderr=fit['Delta_stderr'],
                    status='ok',n_pairs=fit['n_pairs'],negative_pairs=signs['negative_pairs'],zero_pairs=signs['zero_pairs'],
                    min_G=signs['min_G'],lambda_min=report['lambda_min'],control_certified=report['control_certified'])
                print(f"B=0 extended mass scan: m^2/J={mass:g}, Delta={fit['Delta']:.8f}",flush=True)
            rows.append(row)
            pd.DataFrame(rows).sort_values('m_squared_over_J').to_csv(file,index=False)
    result['zero_field_dimensions']=pd.DataFrame(rows).sort_values('m_squared_over_J').reset_index(drop=True)
    return result




"""Paired source jackknife and the extended mass-field dimension map."""


def prepare_source_jackknife(cx,layout,cfg,result):
    out=Path(result['output_dir']);folder=out/'source_jackknife';folder.mkdir(exist_ok=True)
    p=result['probes'];sources=np.asarray(p['source_ids'])
    masses=np.array([0.,2.25,4.]) if QUICK_MODE else np.linspace(0,4,17)
    map_fields=np.unique(np.r_[np.arange(0,8.251,.25),7.875,7.9375,7.95,
        result['thresholds'].last_positive_nT.min(),result['thresholds'].last_positive_nT.max()])
    if QUICK_MODE:
        map_fields=np.unique(np.r_[np.arange(0.,10.001,2.),7.875,
            result['thresholds'].last_positive_nT.min(),result['thresholds'].last_positive_nT.max()])
    signature=array_hash(cx['A'].indptr,cx['A'].indices,cx['X'],layout['a_per_nT'],p['ids'],sources)
    expected=dict(model=jsonable(asdict(cfg)),signature=signature,masses_squared_over_J=masses.tolist(),fields_nT=map_fields.tolist(),
        delete_unit='One source column; all target rows retained.',source_ids=sources.tolist(),
        variance='(S-1)/S * sum((theta_(-s)-mean(theta_(-s)))^2)',
        propagation='Same omitted source across B, baseline and all masses; recompute nonlinear ratio and RMS.',
        estimate='Full-data OLS point estimate, with source-jackknife standard error (no bias correction).',
        sign_policy='Check the entire signed block before jackknifing. No abs, no sign filtering, no resample rescue.',
        scope='Conditional variability across fixed source probes; not total physical/finite-size uncertainty.')
    manifest=folder/'configuration.json'
    if manifest.exists() and json.loads(manifest.read_text())!=expected:
        raise ValueError('Source-jackknife settings differ; use a separate output directory.')
    write_json(manifest,expected)
    original=result['dimensions'].copy()
    raw_lookup={}
    for _,r in original.iterrows():
        if isinstance(r.get('covariance_file'),str) and r.covariance_file:
            raw_lookup[(float(r.mu),float(r.B_nT))]=out/r.covariance_file
    for _,r in result['thresholds'].iterrows():
        for name,b in [('last_positive',r.last_positive_nT),('first_failure',r.first_failure_nT)]:
            path=out/'endpoints'/f'mu{r.mu:g}_{name}.npz'
            if path.exists():raw_lookup[(float(r.mu),float(b))]=path
    evaluated={};replicas={};counter=0

    def evaluate(mass,b):
        nonlocal counter
        key=(float(mass),float(b))
        if key in evaluated:return evaluated[key]
        tag=f'm2J{mass:.6f}_B{b:.12f}'
        summary=folder/(tag+'.json');repfile=folder/(tag+'_replicates.npz')
        if summary.exists():
            row=json.loads(summary.read_text())
            if row['status']=='ok':
                with np.load(repfile) as saved:
                    np.testing.assert_array_equal(saved['source_ids'],sources)
                    replicas[key]=saved['Delta_leave_one_source_out'].copy()
            evaluated[key]=row
            return row
        row=dict(mu=float(mass),B_nT=float(b),status='not_run',
                 Delta=np.nan,Delta_jackknife_stderr=np.nan,Delta_jackknife_bias=np.nan,
                 relative_delta_change=np.nan,relative_delta_change_jackknife_stderr=np.nan,
                 covariance_file='',nonpositive_file='')
        raw=raw_lookup.get(key)
        if raw is not None:
            with np.load(raw) as saved:G=saved['G'].copy()
            existing=original[(original.mu==mass)&np.isclose(original.B_nT,b,rtol=0,atol=1.e-12)]
            if len(existing):
                for name in ['lambda_min','control_certified','linear_residual','reciprocity_error']:
                    if name in existing:row[name]=jsonable(existing.iloc[0][name])
            row['covariance_file']=str(raw.relative_to(out))
        else:
            K,mean,report=make_spinwave(cx,layout,cfg,float(b),float(mass),'pinned_quadratic')
            row.update(report)
            if K is None or not report['stable']:
                row['status']=report['status'];write_json(summary,row);evaluated[key]=row;return row
            G,numerical=measure_covariance(K,p,cfg);row.update(numerical)
        signs,bad=signed_pair_report(G,p);row.update(signs)
        if len(bad):
            row['status']='nonpositive_correlator'
            if not row['covariance_file']:
                path=folder/(tag+'_signed_G.npz')
                np.savez_compressed(path,G=G,target_ids=p['ids'],source_ids=sources,B_nT=b,mu=mass)
                row['covariance_file']=str(path.relative_to(out))
            bad.insert(0,'m_squared_over_J',mass);bad.insert(0,'B_nT',b)
            path=folder/(tag+'_nonpositive.csv.gz');bad.to_csv(path,index=False,compression='gzip')
            row['nonpositive_file']=str(path.relative_to(out))
        else:
            jack=source_jackknife_fit(G,p)
            check=fit_unbinned_line(G,p)['stats']
            np.testing.assert_allclose(jack['Delta'],check['Delta'],rtol=2.e-12,atol=2.e-12)
            replicas[key]=jack.pop('Delta_leave_one_source_out')
            row.update(jack,status='ok',Delta_OLS_stderr=check['Delta_stderr'],
                       r_squared=check['r_squared'],rms_log=check['rms_log'])
            np.savez_compressed(repfile,source_ids=sources,Delta_leave_one_source_out=replicas[key])
        write_json(summary,row);evaluated[key]=row;counter+=1
        print(f"Source jackknife: m^2/J={mass:g}, B={b:.6f}, {row['status']}, "
              f"Delta={row.get('Delta',np.nan):.7f}, SE={row.get('Delta_jackknife_stderr',np.nan):.6f}, "
              f"negative={row.get('negative_pairs','not evaluated')}",flush=True)
        return row

    known={float(r.mu):r.to_dict() for _,r in result['thresholds'].iterrows()}
    thresholds=[]
    with threadpool_limits(limits=1):
        # Preserve source errors for every accepted field in the existing line plots.
        for _,r in original[original.status=='ok'].iterrows():evaluate(r.mu,r.B_nT)
        for mass in masses:
            zero=evaluate(mass,0.)
            if zero['status']!='ok':raise RuntimeError('Invalid zero-field baseline in jackknife map.')
            if float(mass) in known:
                threshold=known[float(mass)].copy()
                for b in map_fields:
                    if b<=threshold['last_positive_nT']+1.e-12:
                        if evaluate(mass,b)['status']!='ok':
                            raise RuntimeError('Earlier sign failure found on dense grid; saved signed entries require a new bracket.')
            else:
                lo=zero;hi=None
                for b in map_fields[map_fields>0]:
                    row=evaluate(mass,b)
                    if row['status']!='ok':hi=row;break
                    lo=row
                if hi is None:raise RuntimeError('Field ceiling reached without the requested sign transition.')
                coarse_lo=lo['B_nT'];coarse_hi=hi['B_nT']
                while hi['B_nT']-lo['B_nT']>.001:
                    row=evaluate(mass,(lo['B_nT']+hi['B_nT'])/2)
                    if row['status']=='ok':lo=row
                    else:hi=row
                threshold=dict(mu=float(mass),Delta0=zero['Delta'],
                    last_positive_nT=lo['B_nT'],first_failure_nT=hi['B_nT'],
                    bracket_width_nT=hi['B_nT']-lo['B_nT'],stop_reason=hi['status'],
                    first_failure_negative_pairs=hi.get('negative_pairs',np.nan),
                    first_failure_min_G=hi.get('min_G',np.nan),
                    first_failure_covariance_file=hi['covariance_file'],
                    first_failure_nonpositive_file=hi['nonpositive_file'],
                    coarse_positive_nT=coarse_lo,coarse_failure_nT=coarse_hi)
            threshold['Delta0_jackknife_stderr']=zero['Delta_jackknife_stderr']
            thresholds.append(threshold)
            pd.DataFrame(thresholds).to_csv(folder/'mass_field_thresholds.csv',index=False)
            print(f"Mass {mass:g} done: positive/sign-failure bracket "
                  f"[{threshold['last_positive_nT']:.6f}, {threshold['first_failure_nT']:.6f}] nT.",flush=True)
    # Propagate matching omitted-source replicas through the nonlinear ratio.
    for key,row in evaluated.items():
        mass,b=key
        if row['status']!='ok':continue
        base=evaluated[(mass,0.)]
        ratio=paired_ratio_replicates(replicas[key],replicas[(mass,0.)])
        row.update(Delta0=base['Delta'],relative_delta_change=(row['Delta']-base['Delta'])/base['Delta'],
            relative_delta_change_jackknife_stderr=float(jackknife_stderr(ratio)))
        np.savez_compressed(folder/f'm2J{mass:.6f}_B{b:.12f}_replicates.npz',source_ids=sources,
            Delta_leave_one_source_out=replicas[key],relative_change_leave_one_source_out=ratio)
    all_cases=pd.DataFrame(list(evaluated.values())).sort_values(['mu','B_nT']).reset_index(drop=True)
    all_cases.to_csv(folder/'mass_field_jackknife.csv',index=False)
    old_masses=np.sort(original.mu.unique())
    # Keep the eight original finite-field masses for existing curves and RMS.
    merged=original.copy()
    errors=all_cases[['mu','B_nT','Delta_jackknife_stderr','relative_delta_change_jackknife_stderr']]
    for name in ['Delta_jackknife_stderr','relative_delta_change_jackknife_stderr']:
        if name in merged:merged=merged.drop(columns=name)
    merged=merged.merge(errors,on=['mu','B_nT'],how='left',validate='one_to_one')
    result['dimensions']=merged
    zero=all_cases[(all_cases.B_nT==0)&(all_cases.status=='ok')].rename(columns={'mu':'m_squared_over_J'})
    result['zero_field_dimensions']=zero
    result['delta_map_dimensions']=all_cases
    result['delta_map_thresholds']=pd.DataFrame(thresholds).sort_values('mu').reset_index(drop=True)
    result['delta_map_fields_nT']=map_fields
    # Equal-weight RMS, preserving cross-mass covariance of the source deletions.
    rms_rows=[]
    for b in result['plot_fields_nT']:
        q=original[np.isclose(original.B_nT,b,rtol=0,atol=1.e-12)]
        if len(q[q.status=='ok'])!=len(old_masses):continue
        blocks=[]
        for mass in old_masses:
            key=(float(mass),float(b))
            blocks.append(paired_ratio_replicates(replicas[key],replicas[(float(mass),0.)]))
        rr=paired_rms_replicates(np.asarray(blocks))
        rms_rows.append(dict(B_nT=float(b),rms_jackknife_stderr=float(jackknife_stderr(rr))))
    result['rms_jackknife']=pd.DataFrame(rms_rows)
    result['source_jackknife_metadata']=expected
    result['rms_jackknife'].to_csv(folder/'rms_jackknife.csv',index=False)
    # Single ordered replicate cube for audit/reuse without hundreds of files.
    valid=[r for r in evaluated.values() if r['status']=='ok']
    np.savez_compressed(folder/'all_source_replicates.npz',source_ids=sources,
        mu=np.array([r['mu'] for r in valid]),B_nT=np.array([r['B_nT'] for r in valid]),
        Delta_leave_one_source_out=np.array([replicas[(r['mu'],r['B_nT'])] for r in valid]))
    model_manifest=out/'scan_configuration.json'
    if model_manifest.exists():
        saved=json.loads(model_manifest.read_text())
        saved['uncertainty']='Source-column delete-one jackknife; paired nonlinear ratio/RMS propagation. OLS SE retained as a diagnostic.'
        write_json(model_manifest,saved)
    return result




"""Actual finer-grid solves and signed negative-pair count diagnostics."""


def factor_and_measure_pinned(cx,layout,cfg,b,mass):
    """Same pinned Gaussian, using one factorization for mean and covariance."""
    a=float(b)*layout['a_per_nT'];pins=pin_weights(cx,mass)
    K=weighted_kernel(cx,np.cos(a),pins)
    lam,er,stable=smallest_eigenpair(K)
    report=dict(mu=float(mass),B_nT=float(b),mode='pinned_quadratic',lambda_min=lam,
        eigen_residual=er,stable=stable,control_certified=False,
        negative_edge_fraction=float(np.mean(np.cos(a)<0)))
    if not stable:
        report['status']='indefinite_Hessian' if lam<0 else 'marginal_Hessian'
        return None,report
    lu=splu(K,permc_spec='MMD_AT_PLUS_A')
    hvec=np.asarray(cx['D'].T@np.sin(a)).ravel();mean=lu.solve(hvec)
    report['shift_equation_residual']=float(np.max(np.abs(K@mean-hvec)))
    maxpin=float(np.max(np.abs(mean[pins>0]))) if np.any(pins>0) else 0.
    maxedge=float(np.max(np.abs(cx['D']@mean)))
    thermal=float(np.sqrt(2*cfg.temperature_over_J/lam))
    report.update(max_abs_mean_at_pinned_sites=maxpin,max_abs_mean_edge_difference=maxedge,
        mean_expansion_small=max(maxpin,maxedge)<=cfg.small_phase_limit,
        thermal_smallness_certified=thermal<=cfg.small_phase_limit,edge_rms_upper_bound=thermal)
    report['control_certified']=bool(report['mean_expansion_small'] and report['thermal_smallness_certified'])
    p=cx['_dense_probes'];n=K.shape[0];ns=len(p['source_ids'])
    G=np.empty((len(p['ids']),ns));maxres=0.;maxchange=0.
    for first in range(0,ns,16):
        last=min(ns,first+16);rhs=np.zeros((n,last-first))
        rhs[p['source_ids'][first:last],np.arange(last-first)]=1.
        sol=lu.solve(rhs);sol+=lu.solve(rhs-K@sol)
        G[:,first:last]=cfg.temperature_over_J*sol[p['ids']]
        maxres=max(maxres,float(np.max(np.abs(K@sol-rhs))))
        if first==0:
            tight=sol[:,:2]+lu.solve(rhs[:,:2]-K@sol[:,:2])
            maxchange=float(np.max(np.abs(tight[p['ids']]-sol[p['ids'],:2])/
                                  np.maximum(np.abs(tight[p['ids']]),1.e-300)))
    block=G[p['source_positions']]
    reciprocity=float(np.max(np.abs(block-block.T))/max(np.max(np.abs(block)),1.e-300))
    if not np.all(np.isfinite(G)) or maxres>1.e-9 or reciprocity>1.e-8:
        raise RuntimeError('Dense covariance failed numerical checks.')
    report.update(status='ok',linear_residual=maxres,reciprocity_error=reciprocity,
                  pair_refinement_relative_change=maxchange,pair_accuracy_warning=maxchange>1.e-4)
    if SAVE_ALL_CORRELATORS:
        report['all_correlators_file']=retain_computed_covariance(K,G,p,cfg)
    return G,report


def prepare_dense_map(cx,layout,cfg,result):
    out=Path(result['output_dir']);folder=out/'dense_map';folder.mkdir(exist_ok=True)
    p=result['probes'];cx['_dense_probes']=p;sources=p['source_ids']
    masses=np.array([0.,2.25,4.]) if QUICK_MODE else np.round(np.arange(0,4.0001,.125),12)
    fields=np.unique(np.round(np.r_[np.arange(0,8.1251,.125),np.arange(7.875,8.046,.01)],12))
    if QUICK_MODE:
        fields=np.array([0.,2.,4.,6.,7.5,7.875,8.,8.125,9.])
    diagnostic_masses=np.array([],float)
    diagnostic_fields=np.array([],float)
    expected=dict(model=jsonable(asdict(cfg)),masses_squared_over_J=masses.tolist(),fields_nT=fields.tolist(),
        diagnostic_masses=diagnostic_masses.tolist(),diagnostic_fields_nT=diagnostic_fields.tolist(),
        signature=array_hash(cx['A'].indptr,cx['A'].indices,cx['X'],layout['a_per_nT'],p['ids'],sources),
        method='Actual signed Gaussian solves; one shared sparse LU per case. 64 delete-one-source fits.',
        counting='All non-self target/source matrix entries, preserving reciprocal entries and signed values.',
        display='Smooth contour rendering between actual finer-grid nodes, with sign failures masked.')
    manifest=folder/'configuration.json'
    if manifest.exists() and json.loads(manifest.read_text())!=expected:
        raise ValueError('Dense map settings differ; choose a separate cache directory.')
    write_json(manifest,expected)
    original_folder=out/'source_jackknife'
    old_metadata=json.loads((original_folder/'configuration.json').read_text())
    if old_metadata['signature']!=expected['signature'] or old_metadata['model']!=expected['model']:
        raise ValueError('The older source-jackknife cache does not match this model and geometry.')
    evaluated={};replicas={}

    def evaluate(mass,b,fit=True):
        key=(round(float(mass),12),round(float(b),12))
        if key in evaluated:return evaluated[key]
        tag=f'm2J{mass:.6f}_B{b:.12f}'
        summary=folder/(tag+'.json');repfile=folder/(tag+'_replicates.npz')
        # Every reused entry was already checked against the same graph/probes.
        reused=False
        if summary.exists():chosen=summary
        elif (original_folder/(tag+'.json')).exists():chosen=original_folder/(tag+'.json');reused=True
        else:chosen=None
        if chosen is not None:
            row=json.loads(chosen.read_text());row['cache_origin']='source_jackknife' if reused else 'dense_map'
            if row['status']=='ok':
                path=(original_folder if reused else folder)/(tag+'_replicates.npz')
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved['source_ids'],sources)
                    replicas[key]=saved['Delta_leave_one_source_out'].copy()
            evaluated[key]=row;return row
        G,row=factor_and_measure_pinned(cx,layout,cfg,b,mass)
        row.update(Delta=np.nan,Delta_jackknife_stderr=np.nan,Delta_OLS_stderr=np.nan,
                   nonpositive_file='',covariance_file='',cache_origin='dense_map')
        if G is not None:
            signs,bad=signed_pair_report(G,p);row.update(signs)
            if len(bad):
                row['status']='nonpositive_correlator'
                bad.insert(0,'m_squared_over_J',mass);bad.insert(0,'B_nT',b)
                path=folder/(tag+'_nonpositive.csv.gz');bad.to_csv(path,index=False,compression='gzip')
                row['nonpositive_file']=str(path.relative_to(out))
            else:
                jack=source_jackknife_fit(G,p)
                replicas[key]=jack.pop('Delta_leave_one_source_out')
                numerical=fit_unbinned_line(G,p)['stats']
                np.testing.assert_allclose(jack['Delta'],numerical['Delta'],rtol=2.e-12,atol=2.e-12)
                row.update(jack,Delta_OLS_stderr=numerical['Delta_stderr'],r_squared=numerical['r_squared'])
                np.savez_compressed(repfile,source_ids=sources,Delta_leave_one_source_out=replicas[key])
        write_json(summary,row);evaluated[key]=row
        print(f"Dense map: m^2/J={mass:g}, B={b:.6f}, {row['status']}, "
              f"negative={row.get('negative_pairs','not evaluated')}",flush=True)
        return row

    old_limits={round(float(r.mu),12):r.to_dict() for _,r in result['delta_map_thresholds'].iterrows()}
    limits=[]
    with threadpool_limits(limits=1):
        for mass in masses:
            lo=evaluate(mass,0.)
            if lo['status']!='ok':raise RuntimeError('Invalid dense zero-field baseline.')
            known=old_limits.get(float(mass))
            if known is not None:
                threshold=known.copy()
                for b in fields:
                    if b<=threshold['last_positive_nT']+1.e-12:
                        row=evaluate(mass,b)
                        if row['status']!='ok':raise RuntimeError('An earlier sign failure was found; signed values exported.')
            else:
                hi=None
                for b in fields[fields>0]:
                    row=evaluate(mass,b)
                    if row['status']!='ok':hi=row;break
                    lo=row
                if hi is None:raise RuntimeError('Dense scan reached its ceiling without a sign transition.')
                while hi['B_nT']-lo['B_nT']>.0005:
                    row=evaluate(mass,(lo['B_nT']+hi['B_nT'])/2)
                    if row['status']=='ok':lo=row
                    else:hi=row
                threshold=dict(mu=float(mass),last_positive_nT=lo['B_nT'],first_failure_nT=hi['B_nT'],
                    bracket_width_nT=hi['B_nT']-lo['B_nT'],stop_reason=hi['status'],
                    first_failure_negative_pairs=hi.get('negative_pairs',np.nan),
                    first_failure_min_G=hi.get('min_G',np.nan),
                    first_failure_nonpositive_file=hi['nonpositive_file'])
            limits.append(threshold)
            pd.DataFrame(limits).to_csv(folder/'thresholds.csv',index=False)
            print(f"Dense mass {mass:g} complete; failure bracket "
                  f"[{threshold['last_positive_nT']:.6f}, {threshold['first_failure_nT']:.6f}] nT.",flush=True)
        counts=[]
    cases=pd.DataFrame(list(evaluated.values())).sort_values(['mu','B_nT']).reset_index(drop=True)
    cases.to_csv(folder/'cases.csv',index=False)
    valid=[r for r in evaluated.values() if r['status']=='ok']
    np.savez_compressed(folder/'source_replicates.npz',source_ids=sources,
        mu=np.array([r['mu'] for r in valid]),B_nT=np.array([r['B_nT'] for r in valid]),
        Delta_leave_one_source_out=np.array([replicas[(round(r['mu'],12),round(r['B_nT'],12))] for r in valid]))
    result['dense_map_dimensions']=cases
    result['dense_map_thresholds']=pd.DataFrame(limits).sort_values('mu').reset_index(drop=True)
    result['dense_map_fields_nT']=fields
    result['negative_pair_counts']=pd.DataFrame(counts)
    result['dense_map_metadata']=expected
    return result




def configure_paper_style():
    plt.rcParams.update({
        'font.family':'serif', 'mathtext.fontset':'cm', 'font.size':8,
        'axes.labelsize':9, 'xtick.labelsize':8, 'ytick.labelsize':8,
        'legend.fontsize':8, 'pdf.fonttype':42, 'ps.fonttype':42,
    })


def h3_lattice_delta(mass_squared_over_J, order=0):
    """H3 positive branch, including isotropic h-series terms through h^(2*order)."""
    mass=np.asarray(mass_squared_over_J,dtype=float)
    if np.any(~np.isfinite(mass)) or np.any(mass<0):
        raise ValueError('m^2/J must be finite and nonnegative.')
    if order not in (0,1,2): raise ValueError('Use continuum, h^2 or isotropic h^4.')
    h2=1/np.sqrt(5.)
    target=mass/(8*h2)
    if order==0: return 1+np.sqrt(1+target)
    def f(x):
        value=x+h2*x*(x+2)/5
        if order==2: value+=h2*h2*(2*x**3+20*x**2+27*x)/105
        return value
    lo=np.zeros_like(target);hi=np.maximum(1.,target)
    for _ in range(80):
        mid=(lo+hi)/2
        below=f(mid)<target
        lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
    x=(lo+hi)/2
    x=np.where(target==0,0.,x)
    return 1+np.sqrt(1+x)


def _cell_edges(centers):
    centers=np.asarray(centers,float)
    if len(centers)<2 or not np.all(np.diff(centers)>0):
        raise ValueError('Plot grid needs at least two strictly increasing coordinates.')
    return np.r_[centers[0]-(centers[1]-centers[0])/2,
                 (centers[:-1]+centers[1:])/2,
                 centers[-1]+(centers[-1]-centers[-2])/2]


def draw_delta_contour_map(result,finish,out):
    """Absolute Delta on mass^2/J (horizontal) and B (vertical), with labelled isolines."""
    dense='dense_map_dimensions' in result
    data=result['dense_map_dimensions'] if dense else result['delta_map_dimensions']
    limits=(result['dense_map_thresholds'] if dense else result['delta_map_thresholds']).sort_values('mu')
    masses=np.sort(limits.mu.unique())
    valid_top=float(limits.last_positive_nT.max())
    top=9.
    fields=np.asarray(result['dense_map_fields_nT'] if dense else result['delta_map_fields_nT'])
    fields=fields[fields<=valid_top+1.e-12]
    values=np.full((len(fields),len(masses)),np.nan);errors=np.full_like(values,np.nan);rows=[]
    for i,b in enumerate(fields):
        for j,mass in enumerate(masses):
            q=data[(data.mu==mass)&np.isclose(data.B_nT,b,rtol=0,atol=1.e-12)]
            row=dict(B_nT=float(b),m_squared_over_J=float(mass),Delta=np.nan,
                     Delta_jackknife_stderr=np.nan,status='undefined_after_first_nonpositive')
            if len(q):
                r=q.iloc[0];row.update(Delta=r.Delta,Delta_jackknife_stderr=r.Delta_jackknife_stderr,status=r.status)
                if r.status=='ok' and b<=limits.iloc[j].last_positive_nT+1.e-12:
                    values[i,j]=r.Delta;errors[i,j]=r.Delta_jackknife_stderr
            rows.append(row)
    pd.DataFrame(rows).to_csv(out/'delta_mass_field_grid.csv',index=False)
    data.rename(columns={'mu':'m_squared_over_J'}).to_csv(out/'delta_mass_field_jackknife.csv',index=False)
    limits.rename(columns={'mu':'m_squared_over_J'}).to_csv(out/'delta_mass_field_thresholds.csv',index=False)
    fig,ax=plt.subplots(figsize=(4.5,3.1))
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dddddd')
    xe=_cell_edges(masses);be=_cell_edges(fields)
    ax.set_facecolor('#dddddd')
    if dense:
        lower=np.floor(float(np.nanmin(values))/.05)*.05
        upper=np.ceil(float(np.nanmax(values))/.05)*.05
        levels_fill=np.linspace(lower,upper,181)
        mesh=ax.contourf(masses,fields,np.ma.masked_invalid(values),levels=levels_fill,
                         cmap=cmap,corner_mask=False)
    else:
        mesh=ax.pcolormesh(xe,be,np.ma.masked_invalid(values),cmap=cmap,shading='flat',rasterized=True)
    # Contours use measured grid nodes and never interpolate through masked signs.
    vmin=float(np.nanmin(values));vmax=float(np.nanmax(values))
    levels=np.arange(np.ceil(vmin/.05)*.05,vmax,.05)
    contour=ax.contour(masses,fields,np.ma.masked_invalid(values),levels=levels,
                       colors='black',linewidths=.65,corner_mask=False)
    label_positions=[]
    for k,level in enumerate(levels):
        target_b=valid_top*(.65 if k==0 else .80)
        row_index=int(np.argmin(np.abs(fields-target_b)))
        row=values[row_index];finite=np.isfinite(row)
        if np.any(finite) and row[finite].min()<=level<=row[finite].max():
            x=float(np.interp(level,row[finite],masses[finite]))
            label_positions.append((x,float(fields[row_index])))
    labels=ax.clabel(contour,inline=True,fontsize=6.4,fmt='%.2f',manual=label_positions)
    from matplotlib import patheffects
    for label in labels:label.set_path_effects([patheffects.withStroke(linewidth=1.6,foreground='white')])
    for j,limit in enumerate(limits.itertuples()):
        ax.add_patch(Rectangle((xe[j],limit.last_positive_nT),xe[j+1]-xe[j],
            max(0,top-limit.last_positive_nT),facecolor='#dddddd',edgecolor='none',zorder=3))
    ax.plot(masses,limits.last_positive_nT,'--',color='.25',lw=.65)
    ax.axvline(2.25,color='red',ls='--',lw=1.,zorder=4)
    bar=fig.colorbar(mesh,ax=ax,pad=.035);bar.set_label(r'$\Delta(m^2,\mathcal{B})$',labelpad=7)
    if dense:
        from matplotlib.ticker import FormatStrFormatter
        bar.set_ticks(np.arange(lower,upper+.025,.05))
        bar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set(xlabel=r'$m^2/J$',ylabel=r'$\mathcal{B}\;[\mathrm{nT}]$',xlim=(0,4),ylim=(0,top),
           yticks=np.arange(0,top+1.,1.))
    finish(fig,ax,'5_delta_mass_field_contours')


def draw_fixed_mass_field_scan(result,finish,out,mass=2.25):
    """Absolute Delta versus B at a fixed mass, with source-jackknife errors."""
    frames=[result['delta_map_dimensions']]
    if 'dense_map_dimensions' in result:
        frames.append(result['dense_map_dimensions'])
    columns=['mu','B_nT','status','Delta','Delta_jackknife_stderr','n_sources',
             'n_pairs','negative_pairs','zero_pairs','min_G','lambda_min','control_certified']
    data=pd.concat([frame[columns] for frame in frames],ignore_index=True)
    table=data.loc[np.isclose(data.mu,mass,rtol=0,atol=1.e-12)].copy()
    table=table.drop_duplicates('B_nT',keep='last').sort_values('B_nT').reset_index(drop=True)
    limits=result.get('dense_map_thresholds',result['delta_map_thresholds'])
    limit=limits.loc[np.isclose(limits.mu,mass,rtol=0,atol=1.e-12)].iloc[0]
    valid=(table.status=='ok')&(table.B_nT<=limit.last_positive_nT+1.e-12)
    q=table.loc[valid]
    if q.empty or not np.isfinite(q[['Delta','Delta_jackknife_stderr']]).all().all():
        raise ValueError('The fixed-mass field scan needs valid source-jackknife estimates.')
    # Retain the full numerical curve; space error bars for a readable template-sized figure.
    table['shown_with_errorbar']=valid & np.isclose(table.B_nT/.5,np.round(table.B_nT/.5),rtol=0,atol=1.e-10)
    table.loc[q.index[-1],'shown_with_errorbar']=True
    points=table.loc[table.shown_with_errorbar]
    table.rename(columns={'mu':'m_squared_over_J'}).to_csv(out/'fixed_mass_2p25_field_scan.csv',index=False)
    fig,ax=plt.subplots(figsize=(3.4,2.3))
    ax.plot(q.B_nT,q.Delta,color='teal',lw=.8,zorder=2)
    ax.errorbar(points.B_nT,points.Delta,yerr=points.Delta_jackknife_stderr,
                fmt='o',color='teal',ecolor='teal',ms=3.6,capsize=1.8,elinewidth=.7,
                markeredgewidth=0,zorder=3,label=rf'$m^2/J={mass:g}$')
    ax.set(xlabel=r'$\mathcal{B}\;[\mathrm{nT}]$',ylabel=r'$\Delta(m^2,\mathcal{B})$',
           xlim=(-.12,8.12),xticks=[0,2,4,6,8])
    ax.legend(frameon=False,fontsize=6.6,loc='upper left')
    ax.grid(alpha=.2,ls='--')
    finish(fig,ax,'7_delta_vs_B_m2J2p25',png_dpi=240)


def draw_zero_field_lattice_comparison(result,finish):
    """The latest zero-field template plot, with source-jackknife error bars."""
    # 1. Match the supplied H2 example's style, keeping the H3 equations and data.
    mass_grid=np.linspace(0,4.0,700)
    fig,ax=plt.subplots(figsize=(3.4,2.3))
    ax.plot(mass_grid,h3_lattice_delta(mass_grid,0),color='0.45',ls='--',lw=.9,label='continuum expression')
    ax.plot(mass_grid,h3_lattice_delta(mass_grid,1),color='firebrick',ls='-',lw=1.,
            label='lattice correction')
    z=result['zero_field_dimensions']
    data_mask=(z.m_squared_over_J>0)&(z.m_squared_over_J<4.0)
    displayed=z.loc[data_mask]
    error_column='Delta_jackknife_stderr' if 'Delta_jackknife_stderr' in displayed else 'Delta_OLS_stderr'
    errorbars=ax.errorbar(displayed.m_squared_over_J,displayed.Delta,yerr=displayed[error_column],fmt='o',color='teal',ecolor='teal',
                ms=3.6,capsize=1.8,elinewidth=.7,markeredgewidth=0,zorder=3,label='numerical data')
    for cap in errorbars[1]:cap.set_markeredgewidth(.7)
    ax.set(xlabel=r'$m^2/J$',ylabel=r'$\Delta(m^2,\mathcal{B}=0)$',xlim=(0.,4.0))
    ax.legend(frameon=False,fontsize=6.6,loc='upper left')
    ax.grid(alpha=.2,ls='--')
    finish(fig,ax,'1_zero_field_mass_dimension',png_dpi=240)



# Fixed physical wire ordering only: no numerical results or field thresholds.
REFERENCE_TOPOLOGY_SHA256 = '58fc74b3ff771eac8db61b18da7cc57add9fab1dbce24262d440fa1dd2d32678'
# Packaging note: the unrelated standalone example wire lists were omitted.
# The paper runs use only the frozen 5.97 parent via 3D/scripts/simulate.py.


# === Runtime driver: no precomputed numerical results below this point. ===

def retain_computed_covariance(K,G,p,cfg):
    """Optional signed raw-block archive, keyed by the freshly built kernel."""
    folder=Path(ACTIVE_CORRELATOR_OUTPUT)/'all_correlators';folder.mkdir(exist_ok=True)
    key=array_hash(K.indptr,K.indices,K.data,p['ids'],p['source_ids'],np.asarray(cfg.temperature_over_J))
    file=folder/(key+'.npz')
    if not file.exists():
        np.savez_compressed(file,G=G,target_ids=p['ids'],source_ids=p['source_ids'],
                            temperature_over_J=cfg.temperature_over_J,kernel_sha256=key)
    return str(file.relative_to(Path(ACTIVE_CORRELATOR_OUTPUT)))

def plot_three_computed_figures(result,cfg,show=False):
    configure_paper_style()
    out=Path(result['output_dir'])/'paper_figures';out.mkdir(exist_ok=True)
    paths=[]
    def finish(fig,axes,stem,png_dpi=300):
        for ax in np.atleast_1d(axes):
            ax.tick_params(direction='in',which='both',top=True,right=True)
        fig.tight_layout()
        for ext in ('png','pdf'):
            path=out/(stem+'.'+ext)
            fig.savefig(path,dpi=png_dpi if ext=='png' else 600,bbox_inches='tight')
            paths.append(str(path))
        if show:plt.show()
        plt.close(fig)
    result['zero_field_dimensions'].to_csv(out/'zero_field_mass_scan.csv',index=False)
    draw_zero_field_lattice_comparison(result,finish)
    draw_delta_contour_map(result,finish,out)
    draw_fixed_mass_field_scan(result,finish,out,mass=2.25)
    write_json(out/'plot_definitions.json',dict(model=asdict(cfg),
        calculation='All correlators, fits, jackknife errors and sign thresholds computed in this run.',
        grid_profile='Reduced check grid' if QUICK_MODE else 'Full publication grid',
        map_B_axis_nT=[0.,9.],map_mass_axis=[0.,4.],reference_mass_squared_over_J=2.25,
        uncertainty=f'{cfg.n_sources}-source delete-one-source jackknife; one standard error; target rows fixed.',
        gray='Excluded beyond the last-positive boundary after first detected nonpositive correlator; no Delta fitted there.',
        interpolation='Filled contours interpolate actual computed nodes; no smoothing of fitted Delta.',
        fourth_order='Isotropic h^4 contribution only.',figure_paths=paths))
    return paths


def collect_computed_nonpositive_entries(result):
    out=Path(result['output_dir']);frames=[];seen=set()
    for name in ['dimensions','delta_map_dimensions','dense_map_dimensions']:
        for _,row in result[name].iterrows():
            relative=row.get('nonpositive_file','')
            if not isinstance(relative,str) or not relative or relative in seen:continue
            seen.add(relative)
            frame=pd.read_csv(out/relative).rename(columns={'mu':'m_squared_over_J'})
            frame['case_file']=relative;frames.append(frame)
    if frames:
        data=pd.concat(frames,ignore_index=True)
        data['_mass_key']=data.m_squared_over_J.round(12)
        data['_field_key']=data.B_nT.round(12)
        data=data.drop_duplicates(['_mass_key','_field_key','target_id','source_id'])
        data=data.drop(columns=['_mass_key','_field_key'])
    else:
        data=pd.DataFrame(columns=['B_nT','m_squared_over_J','target_id','source_id','chord','G','case_file'])
    data.to_csv(out/'all_signed_nonpositive_correlators.csv.gz',index=False,compression='gzip')
    print(f'Reported {len(data):,} signed nonpositive entries across all evaluated failed cases.',flush=True)


def run_zero_field_only(cx, cfg, out, *, show=False):
    """Rebuild the 17-mass zero-field figure without running a magnetic scan."""
    p = make_unbinned_probes(cx, cfg, cfg.n_sources, cfg.outer_shell_width)
    np.savez_compressed(out/'probes.npz', **p)
    masses = np.array([0., 2.25, 4.]) if QUICK_MODE else np.arange(17)/4
    K0 = (12*sp.eye(cx['n'])-cx['A']).tocsc()
    lam, error, stable = smallest_eigenpair(K0)
    if not stable:
        raise RuntimeError('Zero-field massless kernel is not positive definite.')
    rows, replicas = [], []
    for mass in masses:
        K = K0+mass*sp.eye(cx['n'], format='csc')
        G, numerical = measure_covariance(K, p, cfg)
        np.savez_compressed(out/f'zero_field_m2J{mass:g}_signed_G.npz', G=G)
        signs, bad = signed_pair_report(G, p)
        if signs['nonpositive_pairs'] or signs['nonfinite_pairs']:
            bad.to_csv(out/f'zero_field_m2J{mass:g}_nonpositive.csv.gz', index=False, compression='gzip')
            raise RuntimeError('Full signed zero-field block failed; no logarithmic fit or sign filtering.')
        fit = source_jackknife_fit(G, p)
        independent = fit_unbinned_line(G, p)['stats']
        np.testing.assert_allclose(fit['Delta'], independent['Delta'], rtol=0, atol=2.e-12)
        replicas.append(fit.pop('Delta_leave_one_source_out'))
        rows.append(dict(m_squared_over_J=float(mass), B_nT=0., status='ok',
                         **fit, Delta_OLS_stderr=independent['Delta_stderr'], **signs, **numerical))
        print(f'B=0, m^2/J={mass:g}: Delta={fit["Delta"]:.9f}; '
              f'source-jackknife SE={fit["Delta_jackknife_stderr"]:.9f}', flush=True)
    zero = pd.DataFrame(rows)
    for order, name in [(0, 'Delta_continuum'), (1, 'Delta_h2'), (2, 'Delta_isotropic_h4')]:
        zero[name] = h3_lattice_delta(masses, order)
    figures = out/'paper_figures'
    figures.mkdir(exist_ok=True)
    zero.to_csv(figures/'zero_field_mass_scan.csv', index=False)
    np.savez_compressed(out/'source_jackknife_replicates.npz', masses=masses,
                        Delta_leave_one_source_out=np.asarray(replicas))
    write_json(out/'zero_field_diagnostics.json', dict(lambda_min_mass_zero=lam,
        eigen_residual=error, n_targets=len(p['ids']), n_sources=len(p['source_ids']),
        source_selection=cfg.source_selection, radial_layer_matching=cfg.source_selection=='uniform',
        masses_squared_over_J=masses,
        jackknife_interpretation='Source-deletion sensitivity; uniform design is not IID sampling.'))
    configure_paper_style()
    paths = []
    def finish(fig, ax, stem, png_dpi=240):
        ax.tick_params(direction='in', which='both', top=True, right=True)
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            path = figures/(stem+'.'+ext)
            fig.savefig(path, dpi=png_dpi if ext == 'png' else 600, bbox_inches='tight')
            paths.append(str(path))
        if show:
            plt.show()
        plt.close(fig)
    draw_zero_field_lattice_comparison(dict(zero_field_dimensions=zero), finish)
    return paths


def convergence_figures(table, probes, directions, out, *, show=False):
    """Original template figures and direct diagnostics of source-count convergence."""
    configure_paper_style()
    figures = out/'paper_figures'
    figures.mkdir(exist_ok=True)
    paths = []
    counts = np.sort(table.n_sources.unique().astype(int))
    colors = {64: '#6b7280', 128: '#2471a3', 256: '#d68910', 512: 'teal',
              1024: '#6c3483', 2048: '#1a5276'}
    markers = {64: 'v', 128: 's', 256: '^', 512: 'o', 1024: 'D', 2048: 'P'}
    fallback_colors = plt.get_cmap('tab10')
    for i, n in enumerate(counts):
        colors.setdefault(int(n), fallback_colors(i % 10))
        markers.setdefault(int(n), 'o')

    def finish(fig, axes, stem, png_dpi=300):
        for ax in np.atleast_1d(axes).ravel():
            ax.tick_params(direction='in', which='both', top=True, right=True)
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            path = figures/(stem+'.'+ext)
            fig.savefig(path, dpi=png_dpi if ext == 'png' else 600, bbox_inches='tight')
            paths.append(str(path.resolve()))
        if show:
            plt.show()
        plt.close(fig)

    def theory(ax):
        mass = np.linspace(0, 4., 700)
        ax.plot(mass, h3_lattice_delta(mass, 0), color='0.45', ls='--', lw=.9,
                label='continuum expression')
        ax.plot(mass, h3_lattice_delta(mass, 1), color='firebrick', ls='-.', lw=1.,
                label=r'lattice correction $\mathcal{O}[(\mathfrak{a}/\kappa)^2]$')
        ax.plot(mass, h3_lattice_delta(mass, 2), color='crimson', ls='-', lw=1.1,
                label=r'lattice correction $\mathcal{O}[(\mathfrak{a}/\kappa)^4]$')

    # Each source count also gets its own unchanged, publication-size template.
    for n in counts:
        q = table[table.n_sources == n].sort_values('m_squared_over_J')
        def single_finish(fig, ax, stem, png_dpi=240, count=n):
            finish(fig, ax, f'zero_field_uniform_{count}_sources', png_dpi=png_dpi)
        draw_zero_field_lattice_comparison(dict(zero_field_dimensions=q), single_finish)

    # The smallest count is the control; show the requested larger counts together.
    requested = counts[1:]
    fig, axes = plt.subplots(1, len(requested), figsize=(3.4*len(requested), 2.9), sharex=True, sharey=True)
    for ax, n in zip(np.atleast_1d(axes), requested):
        theory(ax)
        q = table[(table.n_sources == n) & (table.m_squared_over_J > 0) & (table.m_squared_over_J < 4)]
        ax.errorbar(q.m_squared_over_J, q.Delta, yerr=q.Delta_jackknife_stderr,
                    fmt='o', color='teal', ms=3.2, capsize=1.8, elinewidth=.7,
                    markeredgewidth=0, zorder=3, label='numerical data')
        ax.set(xlabel=r'$m^2/J$', xlim=(0., 4.), xticks=[0,1,2,3,4],
               title=rf'$N_{{\mathrm{{src}}}}={n}$')
        ax.legend(frameon=False, fontsize=6.1, loc='upper left')
        ax.grid(alpha=.2, ls='--')
    np.atleast_1d(axes)[0].set_ylabel(r'$\Delta(m^2,B=0)$')
    finish(fig, axes, '1_lattice_correction_'+'_'.join(str(n) for n in requested))

    # A common residual scale reveals changes that a full Delta axis can hide.
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for n in counts:
        q = table[table.n_sources == n].sort_values('m_squared_over_J')
        ax.plot(q.m_squared_over_J, q.Delta-q.Delta_h2, marker=markers[n],
                color=colors[n], lw=.9, ms=3.1, label=f'{n} uniform sources')
    ax.axhline(0, color='firebrick', ls='-.', lw=.9)
    ax.set(xlabel=r'$m^2/J$', ylabel=r'$\Delta_{\mathrm{num}}-\Delta_{\mathcal{O}[(\mathfrak{a}/\kappa)^2]}$',
           xlim=(0., 4.))
    ax.legend(frameon=False, fontsize=7, loc='lower left', ncol=2)
    ax.grid(alpha=.2, ls='--')
    finish(fig, ax, '2_delta_convergence_across_masses')

    # Fixed-mass estimate and source-jackknife scaling, with actual point estimates.
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    fixed = table[table.m_squared_over_J == 2.25].sort_values('n_sources')
    ax = axes[0]
    ax.errorbar(fixed.n_sources, fixed.Delta, yerr=fixed.Delta_jackknife_stderr,
                fmt='o-', color='teal', ms=3.8, capsize=2.5, lw=.9,
                label=r'$m^2/J=2.25$')
    ax.axhline(float(h3_lattice_delta(2.25, 1)), color='firebrick', ls='-.', lw=1.,
               label=r'$\mathcal{O}[(\mathfrak{a}/\kappa)^2]$')
    ax.axhline(float(h3_lattice_delta(2.25, 2)), color='crimson', ls='-', lw=1.,
               label=r'$\mathcal{O}[(\mathfrak{a}/\kappa)^4]$')
    ax.set(xlabel=r'$N_{\mathrm{src}}$', ylabel=r'$\Delta(m^2/J=2.25,B=0)$')
    ax.set_xscale('log', base=2)
    ax.set_xticks(counts, [str(n) for n in counts])
    ax.legend(frameon=False, fontsize=6.9, loc='best')
    ax.grid(alpha=.2, ls='--')
    ax = axes[1]
    for mass, color, marker in [(0., '#6b7280', 'v'), (1., '#2471a3', 's'),
                                 (2.25, 'teal', 'o'), (4., '#d68910', '^')]:
        q = table[table.m_squared_over_J == mass].sort_values('n_sources')
        ax.plot(q.n_sources, q.Delta_jackknife_stderr, marker=marker, color=color,
                ms=3.4, lw=.9, label=rf'$m^2/J={mass:g}$')
    reference = float(fixed.iloc[0].Delta_jackknife_stderr)*np.sqrt(counts[0]/counts)
    ax.plot(counts, reference, color='black', lw=.9, ls='--', label=r'$N_{\mathrm{src}}^{-1/2}$ reference')
    ax.set(xlabel=r'$N_{\mathrm{src}}$', ylabel=r'jackknife standard error of $\Delta$')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(counts, [str(n) for n in counts])
    ax.legend(frameon=False, fontsize=6.5, loc='best')
    ax.grid(alpha=.2, ls='--')
    finish(fig, axes, '3_delta_and_jackknife_vs_source_count')

    # Equal-area view confirms that the angular design remains spread over the sphere.
    ncol = min(3, len(counts)) if len(counts) != 4 else 2
    nrow = int(np.ceil(len(counts)/ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3*ncol, 2.2*nrow),
                             sharex=True, sharey=True, squeeze=False)
    for ax, n in zip(axes.ravel(), counts):
        p = probes[n]
        u = directions[p['source_positions']]
        longitude = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
        ax.scatter(longitude, u[:, 2], s=5 if n >= 256 else 9, color=colors[n], linewidths=0)
        ax.set(xlim=(-180, 180), ylim=(-1.03, 1.03), title=rf'$N_{{\mathrm{{src}}}}={n}$',
               xticks=[-180, -90, 0, 90, 180])
        ax.grid(alpha=.2, ls='--')
    for ax in axes[-1]:
        ax.set_xlabel(r'$\varphi\;[\mathrm{deg}]$')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\cos\theta$')
    for ax in axes.ravel()[len(counts):]:
        ax.set_visible(False)
    finish(fig, axes, '4_uniform_source_coverage')
    return paths


def run_uniform_source_convergence(cx, cfg, out, *, counts=(64,128,256,512), show=False):
    """Fresh signed correlators and source jackknife at increasing angular resolutions.

    The previous 64-source radial histogram supplies desired layer fractions.
    Capacity limits, if any, are enforced at the largest count; integer quota
    adjustments are made at the smallest count and scaled identically to all
    counts. Missing quota is sent to the nearest layer with remaining capacity.
    Every count is an independent Fibonacci design, not a nested subset. The
    union solve only reuses identical columns of the same exact inverse.
    """
    from scipy.spatial import SphericalVoronoi
    started = perf_counter()
    counts = np.sort(np.asarray(counts, dtype=int))
    if (len(counts) < 2 or len(np.unique(counts)) != len(counts) or
            np.any(counts < 64) or np.any(counts % 64) or np.any(counts % counts[0])):
        raise ValueError('Require distinct counts >=64, each a multiple of 64 and of the smallest count.')
    masses = np.arange(17, dtype=float)/4
    reference_cfg = Config(**{**asdict(cfg), 'n_sources':64, 'source_selection':'random'})
    reference = make_unbinned_probes(cx, reference_cfg, 64, cfg.outer_shell_width)
    ids = reference['ids']
    rho = reference['probe_rho']
    direction = cx['X'][ids, 1:]
    direction = direction/np.linalg.norm(direction, axis=1)[:, None]
    radii, layer = np.unique(np.round(rho, 7), return_inverse=True)
    base_counts = np.bincount(layer[reference['source_positions']], minlength=len(radii))
    available = np.bincount(layer, minlength=len(radii))
    smallest = int(counts[0])
    largest_multiplier = int(counts[-1]//smallest)
    desired = base_counts*(smallest//64)
    capacity = available//largest_multiplier
    adjusted = np.minimum(desired, capacity)
    transfers = []
    for k in np.flatnonzero(desired > adjusted):
        missing = int(desired[k]-adjusted[k])
        order = np.argsort(np.abs(radii-radii[k]), kind='stable')
        for target in order:
            amount = min(missing, int(capacity[target]-adjusted[target]))
            if amount <= 0:
                continue
            adjusted[target] += amount
            missing -= amount
            transfers.append(dict(from_rho=float(radii[k]), to_rho=float(radii[target]),
                                  slots_at_smallest_count=int(amount),
                                  slots_at_largest_count=int(amount*largest_multiplier)))
            if missing == 0:
                break
        if missing:
            raise ValueError('The requested counts exceed the available radial-layer capacity.')
    np.testing.assert_equal(adjusted.sum(), smallest)
    quota_adjusted = not np.array_equal(desired, adjusted)
    pd.DataFrame(dict(rho_layer=radii, available_vertices=available,
                     desired_at_smallest_count=desired, actual_at_smallest_count=adjusted,
                     desired_fraction=desired/smallest, actual_fraction=adjusted/smallest)).to_csv(
        out/'radial_quota_capacity_adjustment.csv', index=False)
    if quota_adjusted:
        print('Radial capacity adjustment, held identical in fraction across every count:', transfers, flush=True)
    probes, metrics, quota_rows, source_rows = {}, {}, [], []
    for n in counts:
        multiplier = int(n//smallest)
        quotas = multiplier*adjusted
        if np.any(quotas > available):
            raise ValueError('The lattice does not have enough distinct vertices for the radial quotas.')
        if n == 64 and not quota_adjusted:
            slots = reference['source_positions']
        else:
            slots = np.sort(np.concatenate([np.flatnonzero(layer == k)[:int(q)]
                                            for k, q in enumerate(quotas)]))
        pos = uniform_source_positions(direction, slots, rho)
        np.testing.assert_array_equal(np.bincount(layer[pos], minlength=len(radii)), quotas)
        src = ids[pos]
        chord = np.minimum(np.linalg.norm(direction[:, None, :]-direction[pos][None, :, :], axis=2), 2.)
        p = dict(ids=ids, source_ids=src, source_positions=pos, chord=chord,
                 logeps=np.log(4.)-rho[:, None]-rho[pos][None, :],
                 band=reference['band'], probe_rho=rho, source_rho=rho[pos])
        probes[int(n)] = p
        np.savez_compressed(out/f'probes_uniform_{n}.npz', **p)
        u = direction[pos]
        dot = u@u.T
        np.fill_diagonal(dot, -1.)
        nearest = np.degrees(np.arccos(np.clip(dot.max(axis=1), -1, 1)))
        areas = SphericalVoronoi(u).calculate_areas()
        np.testing.assert_allclose(areas.sum(), 4*np.pi, rtol=0, atol=1.e-8)
        metrics[int(n)] = dict(nearest_neighbor_min_deg=float(nearest.min()),
                              nearest_neighbor_mean_deg=float(nearest.mean()),
                              nearest_neighbor_sd_deg=float(nearest.std()),
                              solid_angle_area_cv=float(areas.std()/areas.mean()),
                              mean_source_rho=float(rho[pos].mean()))
        for k, radius in enumerate(radii):
            quota_rows.append(dict(n_sources=int(n), rho_layer=float(radius), count=int(quotas[k]),
                                   fraction=float(quotas[k]/n)))
        for j, (vertex, position) in enumerate(zip(src, pos)):
            source_rows.append(dict(n_sources=int(n), source_column=j, source_id=int(vertex),
                                    shell_position=int(position), rho=float(rho[position]),
                                    unit_x=float(u[j, 0]), unit_y=float(u[j, 1]), unit_z=float(u[j, 2])))
        print(f'Uniform source design {n}: {metrics[int(n)]}', flush=True)
    pd.DataFrame(quota_rows).to_csv(out/'radial_layer_quotas.csv', index=False)
    pd.DataFrame(source_rows).to_csv(out/'source_vertices.csv', index=False)
    union_pos = np.unique(np.concatenate([p['source_positions'] for p in probes.values()]))
    union = dict(ids=ids, source_ids=ids[union_pos], source_positions=union_pos)
    selected_columns = {n:np.searchsorted(union_pos, p['source_positions']) for n, p in probes.items()}
    for n, p in probes.items():
        np.testing.assert_array_equal(union['source_ids'][selected_columns[n]], p['source_ids'])
    print(f'{len(union_pos)} distinct inverse columns cover all {len(counts)} source designs.', flush=True)
    K0 = (12*sp.eye(cx['n'])-cx['A']).tocsc()
    lam, error, stable = smallest_eigenpair(K0)
    if not stable:
        raise RuntimeError('Zero-field massless kernel is not positive definite.')
    # This mode deliberately handles its own archives; the union has no pair-distance arrays.
    if SAVE_ALL_CORRELATORS:
        raise ValueError('Source-convergence mode saves signed fixed-mass blocks itself; omit --save-all-correlators.')
    rows, replicates = [], {}
    for mass in masses:
        K = K0+mass*sp.eye(cx['n'], format='csc')
        G_union, numerical = measure_covariance(K, union, cfg)
        for n, p in probes.items():
            G = G_union[:, selected_columns[n]]
            signs, bad = signed_pair_report(G, p)
            if signs['nonpositive_pairs'] or signs['nonfinite_pairs']:
                np.savez_compressed(out/f'failed_uniform_{n}_m2J{mass:g}_signed_G.npz', G=G)
                bad.to_csv(out/f'failed_uniform_{n}_m2J{mass:g}_entries.csv.gz', index=False, compression='gzip')
                raise RuntimeError('A signed entry failed; no log fit, absolute value or sign filtering.')
            fit = source_jackknife_fit(G, p)
            independent = fit_unbinned_line(G, p)['stats']
            np.testing.assert_allclose(fit['Delta'], independent['Delta'], rtol=0, atol=2.e-12)
            key = f'N{n}_m2J{mass:g}'.replace('.', 'p')
            replicates[key] = fit.pop('Delta_leave_one_source_out')
            row = dict(m_squared_over_J=float(mass), B_nT=0., status='ok',
                       **fit, Delta_OLS_stderr=independent['Delta_stderr'], **signs, **numerical)
            rows.append(row)
            if mass == 2.25:
                np.savez_compressed(out/f'uniform_{n}_m2J2p25_signed_G.npz', G=G)
            print(f'N={n:3d}, m^2/J={mass:4.2f}: Delta={fit["Delta"]:.9f}; '
                  f'JK SE={fit["Delta_jackknife_stderr"]:.9f}; negative={signs["negative_pairs"]}', flush=True)
        pd.DataFrame(rows).to_csv(out/'zero_field_source_convergence.csv', index=False)
    table = pd.DataFrame(rows).sort_values(['n_sources', 'm_squared_over_J'])
    for order, name in [(0, 'Delta_continuum'), (1, 'Delta_h2'), (2, 'Delta_isotropic_h4')]:
        table[name] = h3_lattice_delta(table.m_squared_over_J.to_numpy(), order)
    table.to_csv(out/'zero_field_source_convergence.csv', index=False)
    np.savez_compressed(out/'source_jackknife_replicates.npz', **replicates)
    summary = []
    for index, n in enumerate(counts):
        q = table[table.n_sources == n].sort_values('m_squared_over_J')
        displayed = q[(q.m_squared_over_J > 0) & (q.m_squared_over_J < 4)]
        fixed = q[q.m_squared_over_J == 2.25].iloc[0]
        row = dict(n_sources=int(n), Delta_at_m2J2p25=float(fixed.Delta),
                   jackknife_stderr_at_m2J2p25=float(fixed.Delta_jackknife_stderr),
                   median_jackknife_stderr=float(displayed.Delta_jackknife_stderr.median()),
                   rms_relative_h2_deviation_percent=float(100*np.sqrt(np.mean(((displayed.Delta-displayed.Delta_h2)/displayed.Delta_h2)**2))),
                   **metrics[int(n)])
        if index > 0:
            previous = table[table.n_sources == counts[index-1]].sort_values('m_squared_over_J')
            difference = q.Delta.to_numpy()-previous.Delta.to_numpy()
            row.update(max_abs_delta_change_from_previous=float(np.max(np.abs(difference))),
                       rms_delta_change_from_previous=float(np.sqrt(np.mean(difference**2))),
                       max_relative_delta_change_from_previous_percent=float(100*np.max(np.abs(difference/previous.Delta.to_numpy()))),
                       fixed_mass_error_ratio_to_previous=float(fixed.Delta_jackknife_stderr/previous[previous.m_squared_over_J == 2.25].iloc[0].Delta_jackknife_stderr))
        summary.append(row)
    summary_table = pd.DataFrame(summary)
    summary_table.to_csv(out/'convergence_summary.csv', index=False)
    table[table.m_squared_over_J == 2.25].to_csv(out/'fixed_mass_2p25_convergence.csv', index=False)
    paths = convergence_figures(table, probes, direction, out, show=show)
    write_json(out/'source_convergence_configuration.json', dict(
        model=asdict(cfg), counts=counts, masses_squared_over_J=masses,
        source_method='Independent equal-area Fibonacci designs, matched to distinct vertices with radial-layer quotas scaled from the previous 64-source sample.',
        radial_fractions_exactly_matched=True, source_designs_nested=False,
        radial_fractions_adjusted_from_previous_64=quota_adjusted,
        radial_capacity_transfers=transfers,
        fraction_reassigned_from_previous_64=float(np.sum(np.abs(adjusted-desired))/(2*smallest)),
        selection_uses_correlators=False, n_targets=len(ids), n_distinct_solved_columns=len(union_pos),
        n_pairs_by_source_count={int(n):int(n*(len(ids)-1)) for n in counts},
        lambda_min_mass_zero=lam, eigen_residual=error,
        jackknife='Delete one full source column; keep every target row. Deterministic-design sensitivity, not a finite-size/systematic error estimate.',
        geometry_probes_sha256=array_hash(cx['A'].indptr, cx['A'].indices, cx['X'], *[probes[int(n)]['source_ids'] for n in counts]),
        summary=summary_table, figure_paths=paths, elapsed_seconds=perf_counter()-started))
    (out/'README.txt').write_text(
        'Zero-field source-count convergence: R=5, outer shell width=1.05, T/J=.01.\n'
        'Source counts: '+', '.join(str(n) for n in counts)+'; masses m^2/J=0,.25,...,4.\n'
        'Equal-area Fibonacci directions are assigned to distinct lattice vertices.\n'
        'Radial-layer fractions match exactly across all counts in this run.\n'
        'The original radial fractions are used whenever lattice capacities allow.\n'
        'When a layer saturates, quota is reassigned to the nearest available layer at the\n'
        'smallest count, then scaled identically to every larger count. Capacity changes\n'
        'are recorded in radial_quota_capacity_adjustment.csv and the configuration JSON.\n'
        'The angular designs are not nested, and no correlators or analytic fit quality enter selection.\n'
        'All 6661 other shell targets are retained per source; every signed entry is checked.\n'
        'No distance cuts, absolute values, binning, smoothing or negative-pair deletion.\n'
        'Both reciprocal entries are retained if both vertices are sources.\n'
        'Jackknife errors delete one complete source column, preserving all target rows.\n'
        'They quantify source-deletion sensitivity, not a systematic lattice or finite-size error.\n'
        'Lattice-correction plots retain the original template and display 0<m^2/J<4.\n'
        'All 17 masses, including endpoints, are tabulated; h^4 theory is isotropic only.\n'
        'The residual curves join exact calculated points; their lines do not smooth the data.\n'
        'Every jackknife replicate and all source geometries are saved.\n'
        'Full signed covariance blocks are saved at m^2/J=2.25 for each source count.\n'
        'Other signed blocks are calculated and checked, then released to save disk space.\n'
        'Reproduce from scratch using the single Python file:\n'
        'python3 compute_three_magnetic_figures.py --source-convergence --convergence-counts '
        +' '.join(str(n) for n in counts)+' --output-dir new_convergence\n')
    print('\nSource-count convergence summary:\n'+summary_table.to_string(index=False), flush=True)
    return paths


_DIRECT_STATE = {}


def atomic_direct_npz(path,**arrays):
    import os
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('wb') as handle:np.savez_compressed(handle,**arrays)
    temporary.replace(path)


@njit(cache=True)
def solve_sparse_lu_rows(lp,li,ld,up,ui,ud,pr,pc,rhs):
    """Apply the same SuperLU factors with contiguous rows of right-hand sides.

    This changes data traversal only. Unit-diagonal L, U and both SuperLU
    permutations are retained exactly; iterative refinement still uses K.
    """
    n,ns=rhs.shape;y=np.empty((n,ns))
    for i in range(n):
        for k in range(ns):y[pr[i],k]=rhs[i,k]
    for col in range(n):
        for q in range(lp[col],lp[col+1]):
            row=li[q]
            if row>col:
                value=ld[q]
                for k in range(ns):y[row,k]-=value*y[col,k]
    for col in range(n-1,-1,-1):
        diagonal=0.
        for q in range(up[col],up[col+1]):
            if ui[q]==col:diagonal=ud[q]
        for k in range(ns):y[col,k]/=diagonal
        for q in range(up[col],up[col+1]):
            row=ui[q]
            if row<col:
                value=ud[q]
                for k in range(ns):y[row,k]-=value*y[col,k]
    result=np.empty_like(y)
    for i in range(n):
        for k in range(ns):result[i,k]=y[pc[i],k]
    return result


def prepare_fixed_source_regression(p):
    """Cache only distance statistics, which are identical at every field and mass."""
    off=p['ids'][:,None]!=p['source_ids'][None,:]
    x=np.zeros_like(p['chord'])
    x[off]=2*np.log(p['chord'][off])-p['logeps'][off]
    count=off.sum(axis=0).astype(float)
    center=float(x.sum()/count.sum())
    x[off]-=center
    return dict(off=off,x=x,n=count,sx=x.sum(axis=0),
                sxx=np.einsum('ij,ij->j',x,x),x_center=center)


def fit_fixed_source_regression(G,stats):
    """Exactly the same pooled OLS and source jackknife, with cached x statistics.

    Call only after checking the entire signed block. No selected pairs are
    discarded. All target rows remain in every source-deletion replicate.
    """
    off=stats['off'];x=stats['x'];n=stats['n'];sx=stats['sx'];sxx=stats['sxx']
    if np.any(~np.isfinite(G[off])) or np.any(G[off]<=0):
        raise ValueError('Full signed block failed before logarithmic fitting.')
    y=np.log(G)
    center=float(np.sum(y,where=off)/n.sum())
    y-=center;y[~off]=0.
    sy=y.sum(axis=0);sxy=np.einsum('ij,ij->j',x,y)
    N=float(n.sum());X=float(sx.sum());Y=float(sy.sum());XX=float(sxx.sum());XY=float(sxy.sum())
    denominator=XX-X*X/N;covariance=XY-X*Y/N
    slope=covariance/denominator
    replica=-((XY-sxy)-(X-sx)*(Y-sy)/(N-n))/((XX-sxx)-(X-sx)**2/(N-n))
    delta=float(-slope)
    sst=float(np.einsum('ij,ij->',y,y)-Y*Y/N)
    sse=max(0.,sst-covariance*covariance/denominator)
    return dict(Delta=delta,Delta_jackknife_stderr=float(jackknife_stderr(replica)),
                Delta_jackknife_bias=float((len(replica)-1)*(replica.mean()-delta)),
                Delta_leave_one_source_out=replica,n_sources=len(replica),n_pairs=int(N),
                Delta_OLS_stderr=float(np.sqrt(sse/(N-2)/denominator)),
                r_squared=float(1-sse/sst),rms_log=float(np.sqrt(sse/N)),
                log_amplitude=float(center+Y/N-slope*(stats['x_center']+X/N)))


def init_direct_grid_worker(output_dir,configuration):
    """Workers read only geometry, connection and probes generated by this run."""
    global _DIRECT_STATE
    guard=threadpool_limits(limits=1)
    out=Path(output_dir);cfg=Config(**configuration)
    with np.load(out/'geometry.npz') as saved:
        ball=HoneycombBall(sp.load_npz(out/'adjacency.npz'),saved['X'].copy(),float(saved['radius']),{})
    cx=build_complex(ball,verbose=False)
    with np.load(out/'layout.npz') as saved:
        layout=dict(a_per_nT=saved['a_per_nT'].copy(),theta_per_nT=saved['theta_per_nT'].copy())
    with np.load(out/'probes.npz') as saved:p={k:saved[k].copy() for k in saved.files}
    _DIRECT_STATE=dict(out=out,cfg=cfg,cx=cx,layout=layout,p=p,
                       regression=prepare_fixed_source_regression(p),bases={},guard=guard)


def evaluate_direct_grid_case(task):
    """One checked sparse solve, signed-domain check and source jackknife per case."""
    mass,b=map(float,task);mass=round(mass,12);b=round(b,12)
    state=_DIRECT_STATE;out=state['out'];cfg=state['cfg'];cx=state['cx'];p=state['p']
    folder=out/'direct_cases';tag=f'm2J{mass:.6f}_B{b:.12f}'
    summary=folder/(tag+'.json');repfile=folder/(tag+'_replicates.npz')
    if summary.exists():
        row=json.loads(summary.read_text())
        if row['status']!='ok' or repfile.exists():return row
    row=dict(mu=mass,B_nT=b,status='not_run',Delta=np.nan,Delta_jackknife_stderr=np.nan,
             Delta_OLS_stderr=np.nan,n_sources=len(p['source_ids']),n_pairs=int(state['regression']['n'].sum()),
             negative_pairs=np.nan,zero_pairs=np.nan,min_G=np.nan,lambda_min=np.nan,
             control_certified=False,nonpositive_file='',covariance_file='')
    bases=state['bases']
    if b not in bases:
        a=b*state['layout']['a_per_nT'];weights=np.cos(a)
        K0=weighted_kernel(cx,weights,pin_weights(cx,0.))
        lam,error,_=smallest_eigenpair(K0)
        hvec=np.asarray(cx['D'].T@np.sin(a)).ravel()
        if len(bases)>=4:bases.pop(next(iter(bases)))
        bases[b]=(K0,lam,error,hvec,float(np.mean(weights<0)))
    K0,lambda0,eigenerror,hvec,negative_edge_fraction=bases[b]
    lam=float(lambda0+mass)
    stable=bool(lam>max(1.e-9,10*eigenerror))
    row.update(lambda_min=lam,eigen_residual=float(eigenerror),stable=stable,
               negative_edge_fraction=negative_edge_fraction,mode='pinned_quadratic')
    if not stable:
        row['status']='indefinite_Hessian' if lam<0 else 'marginal_Hessian'
    else:
        K=(K0+mass*sp.eye(cx['n'],format='csc')).tocsc()
        lu=splu(K,permc_spec='MMD_AT_PLUS_A')
        mean=lu.solve(hvec);pins=pin_weights(cx,mass)
        L,U=lu.L,lu.U
        if not np.all(L.diagonal()==1.):raise RuntimeError('Unexpected non-unit SuperLU L diagonal.')
        triangular=(L.indptr,L.indices,L.data,U.indptr,U.indices,U.data,lu.perm_r,lu.perm_c)
        maxpin=float(np.max(np.abs(mean[pins>0]))) if np.any(pins>0) else 0.
        maxedge=float(np.max(np.abs(cx['D']@mean)))
        thermal=float(np.sqrt(2*cfg.temperature_over_J/lam))
        row.update(shift_equation_residual=float(np.max(np.abs(K@mean-hvec))),
                   max_abs_mean_at_pinned_sites=maxpin,max_abs_mean_edge_difference=maxedge,
                   mean_expansion_small=bool(max(maxpin,maxedge)<=cfg.small_phase_limit),
                   thermal_smallness_certified=bool(thermal<=cfg.small_phase_limit),
                   edge_rms_upper_bound=thermal)
        row['control_certified']=bool(row['mean_expansion_small'] and row['thermal_smallness_certified'])
        ns=len(p['source_ids']);G=np.empty((len(p['ids']),ns));maxres=0.;maxchange=0.
        for first in range(0,ns,64):
            last=min(ns,first+64);rhs=np.zeros((cx['n'],last-first))
            rhs[p['source_ids'][first:last],np.arange(last-first)]=1.
            sol=solve_sparse_lu_rows(*triangular,rhs)
            sol+=solve_sparse_lu_rows(*triangular,rhs-K@sol)
            G[:,first:last]=cfg.temperature_over_J*sol[p['ids']]
            maxres=max(maxres,float(np.max(np.abs(K@sol-rhs))))
            if first==0:
                tight=sol[:,:2]+solve_sparse_lu_rows(*triangular,rhs[:,:2]-K@sol[:,:2])
                maxchange=float(np.max(np.abs(tight[p['ids']]-sol[p['ids'],:2])/
                                       np.maximum(np.abs(tight[p['ids']]),1.e-300)))
        block=G[p['source_positions']]
        reciprocity=float(np.max(np.abs(block-block.T))/max(np.max(np.abs(block)),1.e-300))
        if not np.all(np.isfinite(G)) or maxres>1.e-9 or reciprocity>1.e-8:
            raise RuntimeError('Direct-grid covariance failed numerical checks.')
        row.update(linear_residual=maxres,reciprocity_error=reciprocity,
                   pair_refinement_relative_change=maxchange,pair_accuracy_warning=maxchange>1.e-4)
        off=state['regression']['off']
        negative=(G<0)&off;zero=(G==0)&off;badmask=negative|zero
        minimum=float(np.min(G,where=off,initial=np.inf))
        i,j=np.unravel_index(np.argmin(G),G.shape)
        row.update(negative_pairs=int(negative.sum()),zero_pairs=int(zero.sum()),
                   nonpositive_pairs=int(badmask.sum()),nonfinite_pairs=0,min_G=minimum,
                   max_G=float(np.max(G,where=off,initial=-np.inf)),
                   min_target_id=int(p['ids'][i]),min_source_id=int(p['source_ids'][j]),
                   min_pair_chord=float(p['chord'][i,j]))
        if np.any(badmask):
            row['status']='nonpositive_correlator'
            i,j=np.nonzero(badmask)
            bad=pd.DataFrame(dict(B_nT=b,m_squared_over_J=mass,target_id=p['ids'][i],
                                  source_id=p['source_ids'][j],chord=p['chord'][i,j],G=G[i,j]))
            import os
            path=folder/(tag+'_nonpositive.csv.gz')
            temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
            bad.to_csv(temporary,index=False,compression='gzip');temporary.replace(path)
            row['nonpositive_file']=str(path.relative_to(out))
        else:
            fit=fit_fixed_source_regression(G,state['regression'])
            replica=fit.pop('Delta_leave_one_source_out')
            row.update(fit,status='ok')
            atomic_direct_npz(repfile,source_ids=p['source_ids'],Delta_leave_one_source_out=replica)
        # Preserve representative full signed blocks; all bad values are always exported.
        if mass==2.25 and b in (0.,6.,9.):
            path=folder/(tag+'_signed_G.npz')
            atomic_direct_npz(path,G=G,B_nT=b,mu=mass,target_ids=p['ids'],source_ids=p['source_ids'])
            row['covariance_file']=str(path.relative_to(out))
    import os
    temp=summary.with_name(summary.name+f'.{os.getpid()}.tmp');write_json(temp,row);temp.replace(summary)
    return row


def run_direct_three_figure_grid(cx,layout,cfg,out,*,workers=4,show=False):
    """Full original dense grid, with each field/mass solved only once.

    This avoids the redundant coarse and intermediate grids used to construct
    older nine-figure runs. The covariance, fit, source jackknife, fine-grid
    spacing and sign-refinement tolerance are unchanged.
    """
    from concurrent.futures import ProcessPoolExecutor,as_completed
    import multiprocessing
    started=perf_counter();p=make_unbinned_probes(cx,cfg,cfg.n_sources,cfg.outer_shell_width)
    np.savez_compressed(out/'probes.npz',**p)
    folder=out/'direct_cases';folder.mkdir(exist_ok=True)
    masses=np.round(np.arange(0,4.0001,.125),12)
    fields=np.unique(np.round(np.r_[np.arange(0,8.1251,.125),np.arange(7.875,8.046,.01)],12))
    signature=array_hash(cx['A'].indptr,cx['A'].indices,cx['X'],layout['a_per_nT'],p['ids'],p['source_ids'])
    expected=dict(model=jsonable(asdict(cfg)),masses_squared_over_J=masses.tolist(),fields_nT=fields.tolist(),
                  signature=signature,fit='Full signed all-points OLS; delete one complete source column.',
                  transition_tolerance_nT=.0005,method='Sparse LU with iterative refinement; cached distance sufficient statistics.')
    manifest=out/'direct_grid_configuration.json'
    if manifest.exists() and json.loads(manifest.read_text())!=expected:
        raise ValueError('Direct-grid cache settings differ.')
    write_json(manifest,expected)
    evaluated={};counter=0
    def persist():
        pd.DataFrame(list(evaluated.values())).sort_values(['mu','B_nT']).to_csv(out/'direct_grid_cases.csv',index=False)
    def batch(pool,tasks,label):
        nonlocal counter
        tasks=[(round(float(mu),12),round(float(b),12)) for mu,b in tasks]
        tasks=list(dict.fromkeys(key for key in tasks if key not in evaluated))
        futures={pool.submit(evaluate_direct_grid_case,key):key for key in tasks}
        done=0
        for future in as_completed(futures):
            key=futures[future]
            try:row=future.result()
            except BaseException:
                for pending in futures:pending.cancel()
                raise
            evaluated[key]=row;counter+=1;done+=1
            if done%32==0 or done==len(tasks):
                persist()
                print(f'{label}: {done}/{len(tasks)} cases; elapsed {(perf_counter()-started)/60:.1f} min; '
                      f'last m^2/J={row["mu"]:g}, B={row["B_nT"]:.6f}, {row["status"]}',flush=True)
    context=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=int(workers),mp_context=context,
                            initializer=init_direct_grid_worker,initargs=(str(out),asdict(cfg))) as pool:
        # All nodes are measured directly, including rejected signed cells near the boundary.
        batch(pool,[(mass,b) for b in fields for mass in masses],'Fine mass-field grid')
        brackets={}
        for mass in masses:
            rows=sorted((row for (mu,b),row in evaluated.items() if mu==mass),key=lambda row:row['B_nT'])
            if rows[0]['status']!='ok':raise RuntimeError('Invalid zero-field baseline.')
            bad=next((row for row in rows if row['status']!='ok'),None)
            if bad is None:raise RuntimeError('No sign failure reached by the fine-grid field ceiling.')
            good=[row for row in rows if row['status']=='ok' and row['B_nT']<bad['B_nT']]
            brackets[float(mass)]=(good[-1],bad)
        for iteration in range(16):
            tasks=[(mass,(lo['B_nT']+hi['B_nT'])/2) for mass,(lo,hi) in brackets.items()
                   if hi['B_nT']-lo['B_nT']>.0005]
            if not tasks:break
            batch(pool,tasks,f'Sign-boundary refinement {iteration+1}')
            for mass,b in tasks:
                row=evaluated[(round(mass,12),round(b,12))];lo,hi=brackets[mass]
                brackets[mass]=(row,hi) if row['status']=='ok' else (lo,row)
        else:raise RuntimeError('Sign-boundary refinement failed to converge.')
        # Complete two common boundary rows for the contour rendering, and check B=9 explicitly.
        edge_fields=np.unique([min(lo['B_nT'] for lo,hi in brackets.values()),
                               max(lo['B_nT'] for lo,hi in brackets.values())])
        batch(pool,[(mass,b) for b in edge_fields for mass in masses]+[(2.25,9.)],'Boundary rows and B=9 diagnostic')
    limits=[]
    for mass,(lo,hi) in sorted(brackets.items()):
        limits.append(dict(mu=mass,last_positive_nT=lo['B_nT'],first_failure_nT=hi['B_nT'],
                           bracket_width_nT=hi['B_nT']-lo['B_nT'],stop_reason=hi['status'],
                           first_failure_negative_pairs=hi.get('negative_pairs',np.nan),
                           first_failure_min_G=hi.get('min_G',np.nan),
                           first_failure_target_id=hi.get('min_target_id'),first_failure_source_id=hi.get('min_source_id'),
                           first_failure_nonpositive_file=hi['nonpositive_file']))
    cases=pd.DataFrame(list(evaluated.values())).sort_values(['mu','B_nT']).reset_index(drop=True)
    thresholds=pd.DataFrame(limits)
    cases.to_csv(out/'direct_grid_cases.csv',index=False);thresholds.to_csv(out/'thresholds.csv',index=False)
    zero=cases[(cases.B_nT==0)&cases.mu.isin(np.arange(17)/4)].copy()
    zero=zero.rename(columns={'mu':'m_squared_over_J'}).sort_values('m_squared_over_J')
    for order,name in [(0,'Delta_continuum'),(1,'Delta_h2'),(2,'Delta_isotropic_h4')]:
        zero[name]=h3_lattice_delta(zero.m_squared_over_J.to_numpy(),order)
    valid=cases[cases.status=='ok']
    replica=[]
    for row in valid.itertuples():
        path=folder/f'm2J{row.mu:.6f}_B{row.B_nT:.12f}_replicates.npz'
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['source_ids'],p['source_ids'])
            replica.append(saved['Delta_leave_one_source_out'].copy())
    np.savez_compressed(out/'source_jackknife_replicates.npz',source_ids=p['source_ids'],
                        mu=valid.mu.to_numpy(),B_nT=valid.B_nT.to_numpy(),
                        Delta_leave_one_source_out=np.asarray(replica))
    result=dict(output_dir=str(out),probes=p,zero_field_dimensions=zero,
                dimensions=cases.iloc[:0].copy(),delta_map_dimensions=cases.iloc[:0].copy(),
                delta_map_thresholds=thresholds,delta_map_fields_nT=fields,
                dense_map_dimensions=cases,dense_map_thresholds=thresholds,
                dense_map_fields_nT=np.unique(np.r_[fields,edge_fields]))
    collect_computed_nonpositive_entries(result)
    paths=plot_three_computed_figures(result,cfg,show=show)
    write_json(out/'direct_grid_summary.json',dict(configuration=expected,n_evaluated_cases=len(cases),
        n_valid_full_signed_fits=len(valid),n_nonpositive_cases=int((cases.status=='nonpositive_correlator').sum()),
        n_targets=len(p['ids']),n_sources=len(p['source_ids']),n_pairs_per_case=int((len(p['ids'])-1)*len(p['source_ids'])),
        minimum_first_failure_nT=float(thresholds.first_failure_nT.min()),
        maximum_first_failure_nT=float(thresholds.first_failure_nT.max()),
        source_signature=array_hash(p['ids'],p['source_ids']),
        uncertainty='Source-deletion sensitivity; fixed target set; no bias correction or independent-pair error bars.',
        no_source_count_heading=True,figure_paths=paths,elapsed_seconds=perf_counter()-started))
    return paths


def main():
    global QUICK_MODE,SAVE_ALL_CORRELATORS,ACTIVE_CORRELATOR_OUTPUT
    import argparse
    from datetime import datetime
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--radius',type=float,default=5.,help='Geodesic ball radius; default 5. Nonzero-field runs at another radius require --optimize-layout.')
    parser.add_argument('--outer-shell-width',type=float,default=1.05,help='Radial thickness of the boundary measurement shell; default 1.05.')
    parser.add_argument('--quick',action='store_true',help='Reduced-grid end-to-end check; keeps R=5 and 64 sources.')
    parser.add_argument('--n-sources',type=int,default=64,help='Number of distinct source vertices; all shell targets are kept.')
    parser.add_argument('--source-selection',choices=('random','uniform','uniform-matched-2048'),default='random',
        help='Uniform: Fibonacci directions matched to lattice vertices, preserving the random radial-layer counts.')
    parser.add_argument('--direct-grid',action='store_true',help='Compute the full three-figure dense grid once per case, in parallel.')
    parser.add_argument('--workers',type=int,default=4,help='Worker processes for --direct-grid; one linear-algebra thread per worker.')
    parser.add_argument('--zero-field-only',action='store_true',
        help='Recompute only the zero-field mass scan and lattice-correction figure; no wire layout needed.')
    parser.add_argument('--source-convergence',action='store_true',
        help='Recompute B=0 at multiple uniform source counts, with identical radial-layer fractions.')
    parser.add_argument('--convergence-counts',nargs='+',type=int,default=[64,128,256,512],
        help='Source counts for --source-convergence; e.g. 512 1024 2048. The smallest is the control.')
    parser.add_argument('--resume',action='store_true',help='Explicitly resume this script\'s matching output checkpoints.')
    parser.add_argument('--optimize-layout',action='store_true',help='Recompute wire ordering instead of the latest fixed physical ordering.')
    parser.add_argument('--save-all-correlators',action='store_true',help='Save every computed signed covariance block; uses substantially more disk.')
    parser.add_argument('--show',action='store_true',help='Also show the three figures interactively.')
    args=parser.parse_args();QUICK_MODE=bool(args.quick)
    if args.radius!=5. and not (args.zero_field_only or args.source_convergence or args.optimize_layout):
        parser.error('A changed radius needs --zero-field-only, --source-convergence, or --optimize-layout for a new physical wire ordering.')
    if args.direct_grid and (args.quick or args.zero_field_only or args.source_convergence or args.save_all_correlators):
        parser.error('--direct-grid uses the full three-figure grid and representative signed archives; omit other calculation modes.')
    if args.workers<1:parser.error('--workers must be positive.')
    if args.source_convergence and (args.quick or args.save_all_correlators or args.optimize_layout):
        parser.error('--source-convergence uses its full zero-field grid and fixed-mass archives; omit --quick, --save-all-correlators and --optimize-layout.')
    if args.source_convergence:
        args.source_selection='uniform'
    if not args.show:plt.switch_backend('Agg')
    label='convergence' if args.source_convergence else ('zero' if args.zero_field_only else ('check' if QUICK_MODE else 'full'))
    out=(args.output_dir or Path.cwd()/('magnetic_three_'+label+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).expanduser().resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit('Output directory is not empty. Choose a new one for a fresh calculation, or use --resume explicitly.')
    if args.resume and not (out/'standalone_run_configuration.json').exists():
        raise SystemExit('--resume requires a matching checkpoint directory previously created by this script.')
    out.mkdir(parents=True,exist_ok=True)
    SAVE_ALL_CORRELATORS=bool(args.save_all_correlators)
    ACTIVE_CORRELATOR_OUTPUT=str(out)
    started=perf_counter()
    base_masses=(0.,2.25,4.) if QUICK_MODE else (0.,.25,.5,.75,1.,1.5,2.,3.)
    cfg=Config(R=args.radius,outer_shell_width=args.outer_shell_width,n_sources=args.n_sources,seed=24,source_selection=args.source_selection,
        spacing_m=1.e-6,temperature_over_J=.01,masses_mu=base_masses,
        fields_nT=(0.,25.),optimize_at_nT=25.,output_dir=str(out)).validate()
    scan=MagneticScanConfig(step_nT=2. if QUICK_MODE else .5,max_field_nT=25.,
        transition_tolerance_nT=.001,save_every_covariance=args.save_all_correlators).validate()
    run_config=dict(model=jsonable(asdict(cfg)),scan=jsonable(asdict(scan)),quick=QUICK_MODE,
        layout='fresh_optimization' if args.optimize_layout else 'latest_fixed_physical_ordering',
        numerical_results_embedded=False)
    if args.direct_grid:run_config.update(direct_grid=True)
    if args.zero_field_only or args.source_convergence:
        run_config.update(zero_field_only=True, layout='not_needed_at_zero_field')
    if args.source_convergence:
        run_config.update(source_convergence_counts=sorted(args.convergence_counts),
            radial_quota_policy=('exact_multiples_of_previous_64_source_sample'
                if sorted(args.convergence_counts)==[64,128,256,512]
                else 'capacity_constrained_common_radial_fractions'))
    manifest=out/'standalone_run_configuration.json'
    if args.resume and json.loads(manifest.read_text())!=run_config:
        raise SystemExit('Resume settings differ. Use the same flags or choose a fresh output directory.')
    write_json(manifest,run_config)
    print('Fresh calculation: geometry, connection, signed correlators and source jackknife.',flush=True)
    print('Output:',out,flush=True)
    print('Source selection:',cfg.source_selection,flush=True)
    if QUICK_MODE:print('REDUCED CHECK GRID: these are not the final publication-grid figures.',flush=True)
    with threadpool_limits(limits=1):
        ball=honeycomb_ball(cfg.R);cx=build_complex(ball)
        if args.zero_field_only or args.source_convergence:
            np.savez_compressed(out/'geometry.npz', X=ball.X, radius=ball.radius)
            sp.save_npz(out/'adjacency.npz', ball.adjacency)
            write_json(out/'geometry_diagnostics.json', cx['report'])
            paths=(run_uniform_source_convergence(cx,cfg,out,counts=args.convergence_counts,show=args.show) if args.source_convergence
                   else run_zero_field_only(cx,cfg,out,show=args.show))
            for path in paths: print(path,flush=True)
            print(f'Elapsed: {(perf_counter()-started)/60:.2f} minutes.',flush=True)
            return
        if args.optimize_layout:
            if args.resume and (out/'layout.npz').exists():
                with np.load(out/'layout.npz',allow_pickle=False) as saved:
                    rows,cols=saved['rows'].copy(),saved['cols'].copy()
                layout=audit_layout(cx,rows,cols,cfg)
            else:
                before,layout,history=optimize_layout(cx,cfg)
                history.to_csv(out/'wire_optimization_history.csv',index=False)
        else:
            raise RuntimeError('Standalone example omitted. Use 3D/scripts/simulate.py for the paper runs.')
        np.savez_compressed(out/'geometry.npz',X=ball.X,radius=ball.radius)
        sp.save_npz(out/'adjacency.npz',ball.adjacency)
        np.savez_compressed(out/'layout.npz',rows=layout['rows'],cols=layout['cols'],
            a_per_nT=layout['a_per_nT'],theta_per_nT=layout['theta_per_nT'],
            graph_hash=array_hash(cx['A'].indptr,cx['A'].indices,cx['X']))
        write_json(out/'geometry_diagnostics.json',cx['report'])
        write_json(out/'layout_diagnostics.json',layout['report'])
        if args.direct_grid:
            paths=run_direct_three_figure_grid(cx,layout,cfg,out,workers=args.workers,show=args.show)
            for path in paths:print(path,flush=True)
            print(f'Elapsed: {(perf_counter()-started)/60:.2f} minutes.',flush=True)
            return
        complete=(out/'scan_configuration.json').exists() and (out/'thresholds.csv').exists() and (out/'scan.csv').exists()
        complete=complete and len(pd.read_csv(out/'thresholds.csv'))==len(base_masses)
        if args.resume and complete:
            p=make_unbinned_probes(cx,cfg,cfg.n_sources,cfg.outer_shell_width)
            saved=json.loads((out/'scan_configuration.json').read_text())
            signature=array_hash(cx['A'].indptr,cx['A'].indices,cx['X'],layout['a_per_nT'],p['ids'],p['source_ids'])
            if saved['model']!=jsonable(asdict(cfg)) or saved['scan']!=jsonable(asdict(scan)) or saved['graph_layout_probes_sha256']!=signature:
                raise ValueError('Coarse-scan checkpoint does not match the rebuilt model.')
            result=dict(dimensions=pd.read_csv(out/'scan.csv'),thresholds=pd.read_csv(out/'thresholds.csv'),probes=p,output_dir=str(out))
            print('Resuming this run\'s completed coarse scan.',flush=True)
        else:
            result=run_magnetic_scan(cx,layout,cfg,scan,show=False,make_plots=False)
        result=complete_field_grid(cx,layout,cfg,result,step_nT=2. if QUICK_MODE else .25)
        zero_masses=np.array([0.,2.25,4.]) if QUICK_MODE else None
        result=complete_zero_field_scan(cx,layout,cfg,result,masses_squared_over_J=zero_masses)
        result=prepare_source_jackknife(cx,layout,cfg,result)
        result=prepare_dense_map(cx,layout,cfg,result)
    collect_computed_nonpositive_entries(result)
    paths=plot_three_computed_figures(result,cfg,show=args.show)
    print('Three figures saved as PNG and PDF:',flush=True)
    for path in paths:print(path,flush=True)
    print(f'Elapsed: {(perf_counter()-started)/60:.2f} minutes.',flush=True)


if __name__=='__main__':
    main()
