"""Replay the archived positivity brackets against freshly projected phases."""

import csv
import json
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import _intervals as check
from ._numerics import coulomb_phases
from .layout import DATA, REFERENCE_RADIUS, compactify


def verify_matrix(full_dense=False):
    layout = compactify(REFERENCE_RADIUS)
    expected = layout.matrix()
    matrix = sparse.load_npz(DATA/"R11p1546_matrix_csr.npz")
    if matrix.shape != (70281,69730) or matrix.nnz != 218465 or (matrix!=expected).nnz:
        raise ArithmeticError("CSR matrix disagrees with the packed graph")
    dense_path = DATA/"R11p1546_matrix_dense.npz"
    if dense_path.exists():
        with ZipFile(dense_path) as archive, archive.open("layout.npy") as member:
            if np.lib.format.read_magic(member)!=(2,0):
                raise ValueError("Unexpected NumPy file format for the dense matrix")
            if np.lib.format.read_array_header_2_0(member)!=(expected.shape,False,np.dtype("uint8")):
                raise ValueError("Dense matrix header does not match the CSR file")
            if full_dense:
                for start in range(0,matrix.shape[0],96):
                    stop = min(start+96,matrix.shape[0])
                    data = member.read((stop-start)*matrix.shape[1])
                    actual = np.frombuffer(data,dtype=np.uint8).reshape(stop-start,matrix.shape[1])
                    if not np.array_equal(actual,matrix[start:stop].toarray()):
                        raise ArithmeticError(f"Dense matrix does not match CSR beginning at row {start}")
                if member.read(1):
                    raise ValueError("Extra bytes after dense matrix")
    elif full_dense:
        raise FileNotFoundError("The dense archive is not packaged; the sparse CSR check has already passed.")
    print(f"Matrix verified: {matrix.shape[0]:,} × {matrix.shape[1]:,}, {matrix.nnz:,} junctions",flush=True)


def _check_boxes(edges,phase,err,pin,boundary,start,end,boxes,patch_sizes):
    # Test coverage of the entire mass/field rectangle, including shared edges.
    levels = sorted({field for box in boxes for field in box[:2]})
    if not levels or (levels[0],levels[-1])!=(start,end):
        raise ArithmeticError("Certificate does not cover the requested field interval")
    for lo,hi in zip(levels,levels[1:]):
        mid = (lo+hi)/2.
        spans = sorted((a,b) for low,high,a,b in boxes if low<mid<high)
        if not spans or spans[0][0]!=0. or spans[-1][1]!=4. or any(
            u[1]!=v[0] for u,v in zip(spans,spans[1:])
        ):
            raise ArithmeticError("Certificate misses part of the mass interval")
    check.global_comparison(edges,phase,err,pin,0.,end,start=start)
    u,v = edges.T
    graph = check.adjacency(len(pin),u,v,np.ones(len(u),np.int8))
    bd = np.zeros(len(pin),bool)
    bd[boundary] = True
    for depth in range(2,10):
        patches = check.patches(edges,phase,err,pin,0.,bd,graph,end,depth,start=start)
        if max(q.size for q in patches)>1200:
            raise ArithmeticError("Verification patch exceeded its memory guard")
        if [q.size for q in patches]!=patch_sizes:
            continue
        if all(all(q.check(err,lo,hi,(ml+mh)/2.,(mh-ml)/2.) for q in patches)
               for lo,hi,ml,mh in boxes):
            return
    raise ArithmeticError("Could not replay the positive patch checks")


def _witness(edges,phase,err,pin,field,pair):
    # Use a direct SuperLU proposal and bound its residual for the exact phase.
    u,v = edges.T
    n = len(pin)
    nominal = np.cos(field*phase)
    weights_lo,weights_hi = check.weights(phase,err,field,field)
    width = np.maximum(nominal-weights_lo,weights_hi-nominal)+1e-14
    error_operator = sparse.diags(check.rowsum(n,u,v,width)+1e-13)+check.adjacency(n,u,v,width)
    K = check.precision(edges,nominal,pin,4.)
    h,margin,_ = check.global_comparison(edges,phase,err,pin,4.,field,start=field)
    source,target = pair
    rhs = np.zeros(n)
    rhs[source] = 1.
    column = splu(K,permc_spec="MMD_AT_PLUS_A").solve(rhs)
    residual = (abs(rhs-K@column)+error_operator@abs(column)
                +check.ROUND*(rhs+abs(K)@abs(column)+error_operator@abs(column)))
    error = h[target]*max(residual/margin)*(1+check.ROUND)+1e-300
    if column[target]+error>=0:
        raise ArithmeticError("The negative witness did not survive the error bound")
    return float(column[target]),float(error)


def _verify_tip(edges,phase,err,pin,field,pair):
    tip,target = pair
    incident = np.flatnonzero(np.any(edges==tip,axis=1))
    if len(incident)!=2 or target not in edges[incident]:
        raise ArithmeticError("The sign-flipped vertex has an unexpected degree or neighbor")
    remaining = np.ones(len(edges),bool)
    remaining[incident] = False
    assert phase[incident[0]] == -phase[incident[1]]
    largest = abs(phase[incident[0]])
    assert field*(largest-err)>np.pi/2+1e-14
    assert field*(abs(phase[remaining]).max()+err)<np.pi/2-1e-14
    # At a degree-two vertex zero divergence forces exactly opposite phases.
    # After both cosines reverse, flip that vertex's sign. The transformed
    # connected positive-coupling system retains positive pins at the tip
    # and its neighbors. Its strictly positive inverse gives the desired sign.
    excess = field*(largest+err)-(np.pi/2-1e-14)
    neighbors = edges[incident][edges[incident]!=tip]
    assert pin[tip]>4*excess and np.all(pin[neighbors]>2*excess)


def verify_thresholds(selected=()):
    with (DATA/"thresholds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    all_records = json.loads((DATA/"threshold_details.json").read_text())
    found = set()
    for row in rows:
        radius = float(row["radius"])
        if selected and radius not in selected:
            continue
        found.add(radius)
        layout = compactify(radius)
        if layout.vertices!=int(row["vertices"]):
            raise ArithmeticError("Device size differs from the threshold record")
        phase,stats = coulomb_phases(layout.edges,layout.faces,layout.slot_um,layout.family==0,radius)
        err = stats["edge_phase_error_bound_rad"]
        pin = 5.-np.bincount(layout.edges.ravel(),minlength=layout.vertices)
        boundary = layout.boundary()
        low,high = float(row["all_pairs_positive_through_nT"]),float(row["negative_at_mass4_nT"])
        pair = int(row["source"]),int(row["target"])
        if not all(s in boundary for s in pair):
            raise ArithmeticError("Witness falls outside the boundary readout")
        record = all_records[row["radius"]]["device_and_positivity_check"]
        if radius==8.175:
            assert low*(abs(phase).max()+err)<np.pi/2-1e-14
            _verify_tip(layout.edges,phase,err,pin,high,pair)
        else:
            if radius==REFERENCE_RADIUS:
                proof = json.loads((DATA/"certificate_R11p1546.json").read_text())
                start = proof["positive_bonds_through_nT"]
                boxes = proof["certified_boxes"]
            elif radius==8.515:
                proof = record
                start = record["strictly_positive_bonds_through_nT"]
                boxes = record["mass_field_boxes"]
            else:
                proof = record["certificate"]
                start = proof["positive_bonds_through_nT"]
                boxes = proof["mass_field_boxes"]
            assert start*(abs(phase).max()+err)<np.pi/2-1e-14
            if boxes:
                _check_boxes(layout.edges,phase,err,pin,boundary,start,low,boxes,proof["patch_sizes"])
            else:
                assert low == start
            _witness(layout.edges,phase,err,pin,high,pair)
        print(f"R={radius:g}: all boundary pairs positive through {low:.9g} nT; "
              f"negative pair verified at {high:.9g} nT",flush=True)
    if set(selected)-found:
        raise ValueError(f"No bundled threshold for {sorted(set(selected)-found)}")
