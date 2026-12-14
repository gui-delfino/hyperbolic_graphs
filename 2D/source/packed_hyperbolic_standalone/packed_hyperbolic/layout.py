"""Induced radial balls of the reference device, with independent slot packing."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz

DATA = Path(__file__).with_name("data")
REFERENCE_RADIUS = 11.1546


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
    """Cut the supplied R=11.1546 layout and close gaps at 1 μm pitch."""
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
