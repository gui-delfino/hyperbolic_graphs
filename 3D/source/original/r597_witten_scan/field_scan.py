"""Fit boundary exponents at 1 nT after freezing the selected wire layout."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from drift_limited_search.verify_drift import graph,inherited_slots,project,readout
from scalable_layout.r606_geometry import sample_hash
from scalable_layout.r606_solver import FieldSolver
from scalable_layout.run_r606_fields import write_rows,read_rows

LAYOUT = ROOT/"r520_followup/targeted/wire_s32943_e6_trim5.97.npz"
MASSES = np.arange(33)/8


def scan(radius, layout, out, certificate):
    out.mkdir(parents=True,exist_ok=True)
    disk_hash = hashlib.sha256(layout.read_bytes()).hexdigest()
    path=out/f"R{radius:.2f}.csv"
    rows=read_rows(path) if path.exists() else []
    done={float(row["mu"]) for row in rows}
    assert len(done)==len(rows) and done.issubset(set(MASSES))
    assert all(row["layout_sha256"]==disk_hash and float(row["R"])==radius for row in rows)
    if set(MASSES)==done:
        return
    cx=graph(radius)
    slots=inherited_slots(layout,cx["ids"])
    phases,err=project(cx,slots)
    cert=[row for row in read_rows(certificate) if int(row["vertices"])==cx["n"]]
    assert len(cert)==1 and cert[0]["passed"]=="True"
    assert int(cert[0]["edges"])==len(phases)
    phase_peak=np.max(abs(phases))
    assert abs(phase_peak-float(cert[0]["max_abs_a"]))<err+float(cert[0]["phase_error_bound"])
    for parity in (0,1):
        subgroup=slots[cx["parity"]==parity]
        assert len(np.unique(subgroup))==len(subgroup)
    probes=readout(cx,radius)
    boundary=np.zeros(cx["n"],dtype=bool)
    boundary[probes["ids"]]=True
    rho=np.round(cx["rho"],7)
    cutoff=(rho[boundary].min()+rho[~boundary].max())/2
    source_hash=sample_hash(probes["source_ids"])
    meta=dict(layout_sha256=disk_hash,source_sha256=source_hash,
              target_sha256=sample_hash(probes["ids"]),rho_cut=cutoff,
              n_vertices=cx["n"],boundary_fraction=boundary.mean(),
              n_edges=len(phases),max_abs_phase_per_nT=phase_peak,phase_error_bound=err,
              data_origin="direct_frozen_layout")
    solver=FieldSolver(cx,phases,probes,1.,radius,block_size=32,predictor_cache_mib=128)
    for mass in MASSES:
        if mass in done:
            continue
        row=solver.fit(mass)
        assert row["status"]=="positive_fit" and row["zero_pairs"]==row["negative_pairs"]==0
        row.update(meta)
        rows.append(row)
        write_rows(path,rows)
    print(f"Completed R={radius:.2f} with {len(rows)} masses and {row['n_pairs']} pairs per fit",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("radii",type=float,nargs="+")
    p.add_argument("--layout",type=Path,default=LAYOUT)
    p.add_argument("--out",type=Path,default=HERE/"field")
    p.add_argument("--certificate",type=Path)
    args=p.parse_args()
    with threadpool_limits(1):
        for r in args.radii:
            scan(r,args.layout,args.out,args.certificate or args.layout.with_suffix(".certificate.csv"))
