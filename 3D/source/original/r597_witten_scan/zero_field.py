"""Build the matched zero-field lattice measurements on the R=5.97 layout."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent / "zero"
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scalable_layout"))

from correlator_radius_search.geometry import graph
from honeycomb import HoneycombBall
from inherited_radius_geometry import _shell_probes
from r606_geometry import matching, match_old_readout, sample_hash
from r606_solver import FieldSolver
from run_r606_fields import read_rows, write_rows
from compute_three_magnetic_figures import h3_lattice_delta


RADII = [r/100 for r in range(500,596,5)] + [5.97]
MASSES = [i/8 for i in range(33)]
ARCHIVE = ROOT/"scalable_layout/witten_fixed_R6p06"
LAYOUT = ROOT/"r520_followup/targeted/wire_s32943_e6_trim5.97.npz"

def column_order(rows):
    with (ARCHIVE/"results.csv").open() as stream:
        fields=next(csv.reader(stream))
    fields.extend(["archive_origin", "n_vertices", "source_sha256", "target_sha256"])
    return [{k:row.get(k,"") for k in fields} for row in rows]


def build(r):
    graph_data = graph(r)
    graph_data["ball"] = HoneycombBall(graph_data["A"], graph_data["X"], r, {})
    with np.load(LAYOUT) as wire:
        ids = wire["master_ids"]
        take = np.searchsorted(ids, graph_data["ids"])
        np.testing.assert_array_equal(ids[take], graph_data["ids"])
    probes, stats = _shell_probes(graph_data, matching)
    match_old_readout(graph_data, probes, r)
    sources, targets = probes["source_ids"], probes["ids"]
    metadata = dict(R=r, n_vertices=graph_data["n"], n_sources=len(sources), n_targets=len(targets),
                    boundary_fraction=stats["boundary_fraction"], rho_cut=stats["rho_outer"],
                    source_sha256=sample_hash(sources), target_sha256=sample_hash(targets))
    archived_shell = {float(row["R"]):row for row in read_rows(ARCHIVE/"shells.csv")}.get(r)
    archived = {}
    if archived_shell:
        assert metadata["source_sha256"] == archived_shell["source_sha256"]
        for key in ["n_sources", "n_targets", "n_vertices", "rho_cut", "boundary_fraction"]:
            assert metadata[key] == float(archived_shell[key])
        archived = {float(row["mu"]):row for row in read_rows(ARCHIVE/"results.csv")
                    if float(row["R"])==r and float(row["B_nT"])==0}
    rows = {}
    for mu, row in archived.items():
        rows[mu] = dict(row, data_origin="verified_zero_field_archive", archive_origin=row["data_origin"])
    missing = sorted(set(MASSES)-set(rows))
    if missing:
        solver = FieldSolver(graph_data, np.zeros(len(graph_data["edge_u"])), probes, 0., r,
                             block_size=24, predictor_cache_mib=48)
        if archived:
            trial = solver.fit(2.25)
            for key in ["Delta", "Delta_jackknife_stderr"]:
                assert abs(trial[key]-float(archived[2.25][key])) < 1e-9
        for mu in missing:
            rows[mu] = dict(solver.fit(mu), data_origin="direct_zero_field_symmetry", archive_origin="")
    assert sorted(rows)==MASSES
    n_pairs = (len(targets)-1)*len(sources)
    for mu,row in rows.items():
        assert row["status"]=="positive_fit" and int(row["n_pairs"])==n_pairs
        assert int(row["negative_pairs"])==int(row["zero_pairs"])==0
        assert float(row["Delta_jackknife_stderr"])>0 and np.isfinite(float(row["Delta"]))
        assert abs(float(row["Delta_Witten"])-h3_lattice_delta(mu,1.))<1e-12
        row.update(metadata)
    write_rows(OUT/f"R{r:.2f}.csv", column_order([rows[m] for m in MASSES]))
    print(f"R={r:.2f} pairs={n_pairs} archived={len(archived)} direct={len(missing)} source={metadata['source_sha256']}",flush=True)


def collect():
    shells=[]
    for r in RADII:
        path = OUT/f"R{r:.2f}.csv"
        rows = read_rows(path)
        ordered = column_order(rows)
        if list(rows[0]) != list(ordered[0]):
            write_rows(path,ordered)
        assert [float(a["mu"]) for a in rows]==MASSES
        first = rows[0]
        keys=["R","n_vertices","n_sources","n_targets","boundary_fraction","rho_cut","source_sha256","target_sha256"]
        assert all(all(row[k]==first[k] for k in keys) for row in rows)
        shells.append({**{k:first[k] for k in keys},
                       "matched_archive":sum(row["data_origin"]=="verified_zero_field_archive" for row in rows),
                       "direct":sum(row["data_origin"]=="direct_zero_field_symmetry" for row in rows)})
    write_rows(OUT/"shells.csv", shells)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--radii", type=float, nargs="+", default=RADII)
    args.add_argument("--collect", action="store_true")
    opts=args.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        if opts.collect:
            collect()
        else:
            for radius in opts.radii:
                if radius not in RADII:
                    raise ValueError(radius)
                build(radius)
