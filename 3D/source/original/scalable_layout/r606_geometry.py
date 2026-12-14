"""Load the archived R=6.06 array without compacting slots and select probes."""
from pathlib import Path
import sys
import hashlib

import numpy as np
from scipy.constants import h, e
from scipy.sparse import coo_matrix
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from correlator_radius_search.geometry import graph
from correlator_radius_search.project import project
from honeycomb import HoneycombBall
from inherited_radius_geometry import _shell_probes

ARCHIVED = ROOT/'correlator_radius_search/candidate_R6.055_s1531_ep12.npz'
PREVIOUS = ROOT/'scalable_layout/fixed_R5p50/wire_layout.npz'
RADII = [k / 100 for k in range(500, 606, 5)] + [6.06]


def matching(directions, reference_positions, probe_rho):
    """Same two Hungarian assignments as the preceding run, with bounded cost blocks."""
    ns = len(reference_positions)
    i = np.arange(ns, dtype=float)
    z = 1.0-2.0*(i+.5)/ns
    phi = np.pi*(3-np.sqrt(5.))*i
    ideal = np.column_stack((np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z))
    _, layer = np.unique(np.round(probe_rho, 7), return_inverse=True)
    quota = layer[reference_positions]
    groups = [np.flatnonzero(layer==ell) for ell in range(int(layer.max())+1)]
    minimum = np.empty((ns,len(groups)))
    for ell, candidates in enumerate(groups):
        nearest = np.full(ns, np.inf)
        for j in range(0,len(candidates),256):
            subset = candidates[j:j+256]
            distances = np.maximum(0.,1.-ideal @ directions[subset].T)
            nearest = np.minimum(nearest, distances.min(axis=1))
        minimum[:,ell] = nearest
    row, col = linear_sum_assignment(minimum[:,quota])
    assigned = np.empty(ns,dtype=int)
    assigned[row] = quota[col]
    vertices = np.empty(ns,dtype=int)
    for ell in np.unique(assigned):
        source_rows = np.flatnonzero(assigned==ell)
        candidates = groups[ell]
        costs = np.maximum(0.,1.-ideal[source_rows] @ directions[candidates].T)
        row, col = linear_sum_assignment(costs)
        vertices[source_rows[row]] = candidates[col]
    assert len(np.unique(vertices))==ns
    np.testing.assert_array_equal(np.sort(layer[vertices]),np.sort(quota))
    return np.sort(vertices)


def get_layout(radius):
    cx = graph(radius)
    cx['ball'] = HoneycombBall(cx['A'],cx['X'],radius,{})
    with np.load(ARCHIVED) as data:
        ids = data['master_ids']
        take = np.searchsorted(ids,cx['ids'])
        np.testing.assert_array_equal(ids[take],cx['ids'])
        slots = data['slots'][take]
    phases, error = project(cx,slots)
    F=cx['F']
    areas = (slots[F[:,1]]-slots[F[:,0]])*(slots[F[:,3]]-slots[F[:,2]])
    # Each neighbor lookup is on the oriented side of the bipartite embedding.
    edge_table=coo_matrix((np.arange(1,len(phases)+1),(cx['edge_u'],cx['edge_v'])),shape=cx['A'].shape).tocsr()
    flux=np.zeros(len(F))
    for ri,ci,sign in [(0,2,1),(0,3,-1),(1,3,1),(1,2,-1)]:
        idx=np.asarray(edge_table[F[:,ri],F[:,ci]]).ravel()-1
        assert (idx>=0).all()
        flux+=sign*phases[idx]
    stokes=float(np.max(np.abs(flux-2*np.pi*1e-21*(2*e)/h*areas)))
    if stokes>1e-8:raise ArithmeticError('Face flux mismatch')
    probes,stats=_shell_probes(cx, matching)
    return cx,probes,phases,dict(R=radius,n_vertices=cx['n'],n_targets=stats['n_targets'],
                                n_sources=stats['n_sources'],rho_cut=stats['rho_outer'],
                                boundary_fraction=stats['boundary_fraction'],
                                boundary_shell_width=stats['boundary_shell_width'],
                                n_edges=len(phases),n_faces=len(F),
                                max_abs_phase_per_nT=float(np.max(np.abs(phases))),
                                phase_error_bound=error,stokes_residual=stokes)


def match_old_readout(cx, probes, radius):
    """Use the original physical 1,024 sources when a verified 0 nT archive exists."""
    if radius>5.50:
        return None
    with np.load(PREVIOUS) as data:
        take=data['X'][:,0]<=np.cosh(radius)*(1+1.e-12)
        X=data['X'][take]
    if len(X)!=cx['n']:
        raise ValueError('Previous radius geometry has a different order')
    dist,where=cKDTree(cx['X'][:,1:]).query(X[:,1:])
    if dist.max()>2e-7 or len(np.unique(where))!=len(X):
        raise ValueError('Cannot match previous lattice sites uniquely')
    # Evaluate the same historical design on its original coordinates. Its
    # bipartite graph, frequencies, predictors and sites are field independent.
    old={'X':X,'ball':HoneycombBall(None,X,radius,{})}
    before,_ = _shell_probes(old, matching)
    np.testing.assert_array_equal(np.sort(where[before['ids']]), np.sort(probes['ids']))
    # Match the full induced graph, including every junction, as well as the sites.
    with np.load(PREVIOUS) as data:
        edge_u=np.searchsorted(data['master_ids'],data['edge_row_master_id'])
        edge_v=np.searchsorted(data['master_ids'],data['edge_column_master_id'])
    selected=take[edge_u]&take[edge_v]
    convert=np.full(len(take),-1,dtype=int)
    convert[take]=where
    u,v=convert[edge_u[selected]],convert[edge_v[selected]]
    if len(u)!=len(cx['edge_u']) or not np.all(cx['A'][u,v].A1==1):
        raise ValueError('Previous graph junctions differ')
    src=where[before['source_ids']]
    to_pos=np.full(len(X),-1,dtype=int)
    to_pos[probes['ids']]=np.arange(len(probes['ids']))
    probes.update(source_ids=src,source_positions=to_pos[src])
    assert min(probes['source_positions'])>=0
    return float(dist.max())


def sample_hash(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
