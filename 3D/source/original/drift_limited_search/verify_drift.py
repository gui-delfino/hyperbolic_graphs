"""Compare a frozen layout with the earlier R=5.50 layout on the same inner ball.

The integer test compares the raw edge cochains up to vertex gradients and an
overall sign. A match proves identical cosines after Coulomb projection on
every induced subgraph and for every field, hence identical Gaussian
covariances at every stable mass. Nonidentical layouts can be checked directly
against the archived 1 nT boundary fits and matched-pair responses.
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scalable_layout"))
from correlator_radius_search.geometry import graph, master
from correlator_radius_search.project import project

OLD = ROOT / "scalable_layout/fixed_R5p50/wire_layout.npz"
REFERENCE = ROOT / "scalable_layout/witten_fields_R5p00_to_R5p50/comparison.csv"


@lru_cache(maxsize=1)
def old_slots():
    """Index the old physical slots by site IDs in the R6.22 master geometry."""
    g = master()
    with np.load(OLD) as data:
        dist, ids = cKDTree(g["X"][:, 1:]).query(data["X"][:, 1:])
        assert len(np.unique(ids)) == len(ids) and max(dist) < 2e-7
        np.testing.assert_array_equal(g["parity"][ids], data["parity"])
        result = np.full(len(g["parity"]), -1, dtype=np.int64)
        result[ids] = data["slots"]
    return result


def inherited_slots(file, site_ids):
    with np.load(file) as data:
        ids, slots = data["master_ids"], data["slots"]
        assert np.issubdtype(slots.dtype, np.integer)
        order = np.argsort(ids)
        sorted_ids = ids[order]
        assert np.all(np.diff(sorted_ids) > 0)
        positions = np.searchsorted(sorted_ids, site_ids)
        if np.any(positions >= len(ids)) or not np.array_equal(sorted_ids[positions], site_ids):
            raise ValueError("Candidate is missing requested lattice sites")
        return slots[order[positions]].astype(np.int64)


def gauge_identity(cx, previous, current):
    """Return sign and integer spanning-tree cycle residual information."""
    u, v = cx["edge_u"], cx["edge_v"]
    assert np.min(previous) >= 0 and np.min(current) >= 0
    largest_slot = int(max(previous.max(), current.max()))
    assert 8 * max(largest_slot, 1)**2 * cx["n"] < np.iinfo(np.int64).max
    assert np.all(cx["parity"][u] == 0) and np.all(cx["parity"][v] == 1)
    order, parent = breadth_first_order(cx["A"], 0, directed=False)
    if len(order) != cx["n"]:
        raise ValueError("Disconnected physical graph")
    children = order[1:]
    parents = parent[children]
    direction = np.where(cx["parity"][children] == 0, 1, -1)
    worst = []
    for sign in (1, -1):
        increment = direction * (current[children] * current[parents]
                                 - sign * previous[children] * previous[parents])
        potential = np.zeros(cx["n"], dtype=np.int64)
        for node, ancestor, change in zip(children, parents, increment):
            potential[node] = potential[ancestor] + change
        defect = current[u]*current[v] - sign*previous[u]*previous[v] - (potential[u]-potential[v])
        peak = int(np.abs(defect).max())
        if peak == 0:
            return {"exact": True, "reference_sign": sign, "peak_cycle_defect": 0}
        worst.append(peak)
    return {"exact": False, "reference_sign": None, "peak_cycle_defect": min(worst)}


@lru_cache(maxsize=1)
def read_reference():
    with REFERENCE.open() as stream:
        return {(float(r["R"]), float(r["mu"])): r for r in csv.DictReader(stream)}


def reference_drift(radius, mass):
    row = read_reference()[radius, mass]
    return float(row["Delta_0nT"]), float(row["Delta_1nT_minus_0nT"])


def readout(cx, radius):
    from honeycomb import HoneycombBall
    from inherited_radius_geometry import _shell_probes
    from r606_geometry import matching, match_old_readout

    cx["ball"] = HoneycombBall(cx["A"], cx["X"], radius, {})
    probes, _ = _shell_probes(cx, matching)
    match_old_readout(cx, probes, radius)
    return probes


def pair_drift(cx, probes, phase_arrays):
    """Return |G1/G0-1| statistics on the same off-diagonal measured pairs."""
    from scalable_layer_search.pair_response import covariance_factors
    from compute_three_magnetic_figures import solve_sparse_lu_rows

    systems = [covariance_factors(cx, 2.25, a) for a in (np.zeros_like(phase_arrays[0]), *phase_arrays)]
    source, target = probes["source_ids"], probes["ids"]
    count = len(target)-1
    change = np.empty((len(phase_arrays), count*len(source)))
    for start in range(0, len(source), 32):
        selection = source[start:start+32]
        rhs = np.zeros((cx["n"], len(selection)))
        rhs[selection, np.arange(len(selection))] = 1
        keep = target[:, None] != selection
        for i, (kernel, factors) in enumerate(systems):
            sol = solve_sparse_lu_rows(*factors, rhs)
            sol += solve_sparse_lu_rows(*factors, rhs-kernel@sol)
            assert np.max(np.abs(kernel@sol-rhs)) < 1e-11
            values = sol[target][keep]
            if np.any(values <= 0):
                raise ArithmeticError("A measured pair has nonpositive covariance")
            if i == 0:
                baseline = values
            else:
                stop = start + len(selection)
                change[i-1,start*count:stop*count] = 100 * np.abs(values/baseline - 1)
    return [{"median_absolute_percent": float(np.median(row)),
             "p95_absolute_percent": float(np.percentile(row, 95)),
             "max_absolute_percent": float(np.max(row))} for row in change]


def check(file, radius, masses=None, pairs=False, exact_only=False):
    if not (5 <= radius <= 5.5):
        raise ValueError("Baseline physical layouts are available over 5.00–5.50")
    cx = graph(radius)
    current = inherited_slots(file, cx["ids"])
    for parity in (0, 1):
        family = current[cx["parity"] == parity]
        if len(np.unique(family)) != len(family):
            raise ValueError("Repeated physical slots in a wire family")
    previous = old_slots()[cx["ids"]]
    record = {"R":radius, "sites":cx["n"], "edges":len(cx["edge_u"]),
              **gauge_identity(cx, previous, current)}
    if exact_only:
        return record
    if masses is None:
        masses = sorted(mu for r, mu in read_reference() if r == radius)
    if not masses or any((radius, m) not in read_reference() for m in masses):
        raise ValueError("Requested radius/mass has no archived matched zero-field fit")
    if not record["exact"]:
        from r606_solver import FieldSolver
        probes = readout(cx, radius)
        phase, err = project(cx, current)
        record["phase_error_bound"] = err
        solver = FieldSolver(cx,phase,probes,1.,radius,block_size=32)
    rows = []
    for mu in masses:
        zero, old = reference_drift(radius, mu)
        if record["exact"]:
            new = old
        else:
            row = solver.fit(mu)
            if row["status"] != "positive_fit":
                raise RuntimeError(f"Nonpositive fit at R={radius}, mu={mu}: {row['status']}")
            new = float(row["Delta"] - zero)
        rows.append({"mass":mu,"baseline_shift":old,"candidate_shift":new,
                     "no_greater":bool(abs(new) <= abs(old))})
    record.update(masses=rows, maximum_abs_drift_ratio=max(abs(row["candidate_shift"]/row["baseline_shift"]) for row in rows),
                  mass_grid_passes=all(row["no_greater"] for row in rows))
    if pairs and record["exact"]:
        record["pair_test"]={"all_fields_masses_and_site_pairs_identical":True}
    elif pairs:
        p0, _ = project(cx, previous)
        old, new = pair_drift(cx, probes, [p0, phase])
        record["pair_test"] = {"mass":2.25,"old":old,"candidate":new,
                               "median_no_greater":new["median_absolute_percent"] <= old["median_absolute_percent"]}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout",type=Path)
    parser.add_argument("--radii",type=float,nargs="+",default=[5.])
    parser.add_argument("--masses",type=float,nargs="+")
    parser.add_argument("--pairs",action="store_true")
    parser.add_argument("--exact-only",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        result = [check(args.layout,r,args.masses,args.pairs,args.exact_only) for r in args.radii]
    text = json.dumps({"layout":str(args.layout),"checks":result},indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
