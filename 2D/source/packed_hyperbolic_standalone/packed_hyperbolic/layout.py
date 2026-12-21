"""Induced radial balls of the reference device, with independent slot packing."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz

DATA = Path(__file__).with_name("data")
REFERENCE_RADIUS = 11.8584


@lru_cache(maxsize=1)
def _reference():
    with np.load(DATA / "reference_graph.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _shell_count(radius, keys):
    # Native shell keys represent a+b*(1+sqrt(5))/2. Compare those keys
    # directly with the Poincare-ball cutoff using high-precision arithmetic.
    with localcontext() as ctx:
        ctx.prec = 65
        sqrt5 = Decimal(5).sqrt()
        phi = (1+sqrt5)/2
        r = Decimal(str(radius))
        cutoff = ((r.exp()+(-r).exp())/2-1)*sqrt5/2
        left, right = 0, len(keys)
        while left < right:
            middle = (left+right)//2
            a, b = map(int, keys[middle])
            if a+b*phi <= cutoff:
                left = middle+1
            else:
                right = middle
    return left


@dataclass(frozen=True)
class Layout:
    """One vertex per wire, with all slot coordinates stated in micrometers."""
    radius: float
    slot_um: np.ndarray
    family: np.ndarray
    edges: np.ndarray
    faces: np.ndarray
    vertex_shell: np.ndarray
    shell_radii: np.ndarray
    theta: np.ndarray

    @property
    def vertices(self):
        return len(self.slot_um)

    @property
    def rho(self):
        return self.shell_radii[self.vertex_shell]

    def wire_ids(self, family):
        """Original vertex IDs in physical order for either wire family."""
        wire_ids = np.flatnonzero(self.family == family)
        return wire_ids[np.argsort(self.slot_um[wire_ids])]

    def boundary(self):
        """Keep complete outer shells with population closest to 61.8%."""
        counts = np.r_[0, np.cumsum(np.bincount(self.vertex_shell))]
        interior = counts[-2::-1]  # With ties, choose the smaller readout.
        start = interior[np.argmin(abs(500*interior - 191*self.vertices))]
        return np.arange(start,self.vertices,dtype=np.int32)

    def matrix(self):
        """Rows and columns are physical slots. Ones are intended junctions."""
        rows, columns = self.slot_um[self.edges].T
        n_rows = int(np.count_nonzero(self.family == 0))
        return csr_matrix((np.ones(len(self.edges),dtype=np.uint8),(rows,columns)),
                          shape=(n_rows,self.vertices-n_rows))

    def longest_wire_um(self):
        """Longest first-to-last intended junction span on either family."""
        first = np.full(self.vertices,self.vertices,dtype=np.int32)
        last = np.full(self.vertices,-1,dtype=np.int32)
        u,v = self.edges.T
        for line,opposite in ((u,v),(v,u)):
            np.minimum.at(first,line,self.slot_um[opposite])
            np.maximum.at(last,line,self.slot_um[opposite])
        return int(max(0,np.max(last-first)))

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True,exist_ok=True)
        save_npz(directory/"junction_matrix_csr.npz",self.matrix(),compressed=True)
        np.savez_compressed(directory/"layout.npz", radius=self.radius, slot_um=self.slot_um,
                            family_0_row_1_column=self.family, edge_vertices=self.edges,
                            faces=self.faces, vertex_shell=self.vertex_shell, shell_radii=self.shell_radii,
                            theta=self.theta, row_vertex_ids=self.wire_ids(0), column_vertex_ids=self.wire_ids(1))


def compactify(radius):
    """Cut the supplied R=11.8584 layout and close gaps at 1 μm pitch."""
    radius = float(radius)
    if not 0 <= radius <= REFERENCE_RADIUS:
        raise ValueError(f"radius must be between 0 and {REFERENCE_RADIUS}")
    graph = _reference()
    shells = _shell_count(radius,graph["time_keys"])
    count = int(np.searchsorted(graph["shell"],shells))
    old = graph["slots"][:count]
    family = graph["parity"][:count]
    slots = np.empty(count,dtype=np.int32)
    for orientation in (0,1):
        keep = family == orientation
        # Sorting the distinct old coordinates gives the rank map. A row
        # and a column have independent maps, both starting at slot zero.
        distinct,rank = np.unique(old[keep],return_inverse=True)
        if len(distinct) != np.count_nonzero(keep):
            raise ValueError("Two wires of one family share a slot")
        slots[keep] = rank.reshape(-1)
    edges = graph["edges"][graph["edges"].max(axis=1)<count]
    faces = graph["faces"][graph["faces"].max(axis=1)<count]
    return Layout(radius,slots,family.copy(),edges,faces,graph["shell"][:count].copy(),
                  graph["shell_radii"][:shells].copy(),graph["theta"][:count].copy())


def crossings(edges):
    """Count inclusive horizontal/vertical segment intersections by a row sweep."""
    if not len(edges):
        return 0
    yr, rows = np.unique(edges[:, 0], return_inverse=True)
    xc, cols = np.unique(edges[:, 1], return_inverse=True)
    rows, cols = rows.ravel(), cols.ravel()
    left = np.full(len(yr), len(xc), np.int32)
    right = np.full(len(yr), -1, np.int32)
    bottom = np.full(len(xc), len(yr), np.int32)
    top = np.full(len(xc), -1, np.int32)
    np.minimum.at(left, rows, cols)
    np.maximum.at(right, rows, cols)
    np.minimum.at(bottom, cols, rows)
    np.maximum.at(top, cols, rows)
    starts = np.argsort(bottom)
    stops = np.argsort(top)
    by_start, by_stop = bottom[starts].tolist(), top[stops].tolist()
    starts, stops = starts.tolist(), stops.tolist()
    tree = [0] * (len(xc) + 1)

    def add(col, step):
        i = col + 1
        while i < len(tree):
            tree[i] += step
            i += i & -i

    def count(end):
        result = 0
        while end:
            result += tree[end]
            end -= end & -end
        return result

    total = a = b = 0
    for y, (lo, hi) in enumerate(zip(left.tolist(), right.tolist())):
        while a < len(starts) and by_start[a] <= y:
            add(starts[a], 1)
            a += 1
        while b < len(stops) and by_stop[b] < y:
            add(stops[b], -1)
            b += 1
        total += count(hi + 1) - count(lo)
    return total

def layered_slots(layout, root=158889):
    """Rebuild the two orders on the full reference disk before restriction.

    Use undirected graph distance from the exposed root. Within a distance
    layer use the viewing angle in the Klein disk, reversed for columns.
    Smaller disks keep these relative orders and close gaps independently.
    """
    from scipy.sparse.csgraph import shortest_path
    if layout.vertices != 282131 or layout.family[root] != 0:
        raise ValueError("Rebuild on the full reference disk with a horizontal root")
    u, v = layout.edges.T
    n = layout.vertices
    graph = csr_matrix((np.ones(len(u),np.int8),(u,v)),shape=(n,n))
    distance = shortest_path(graph, directed=False, unweighted=True, indices=root)
    if not np.isfinite(distance).all() or not np.all(abs(distance[u]-distance[v])==1):
        raise ArithmeticError("Unexpected distance layers")
    z = np.tanh(layout.rho)*np.exp(1j*layout.theta)
    angle = np.angle((z-z[root])/(-z[root]))
    ids = np.lexsort((angle*(1.-2.*layout.family),distance))
    slots = np.empty(n,dtype=np.int32)
    for family in (0,1):
        vertices = ids[layout.family[ids]==family]
        slots[vertices] = np.arange(len(vertices))
    if crossings(slots[layout.edges]) != len(layout.edges):
        raise ArithmeticError("Layered wire order has an unintended crossing")
    return slots
