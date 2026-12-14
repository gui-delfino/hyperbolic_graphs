"""Checkpointed, single-worker mass scan on the independently verified R=6.06 layout."""
from pathlib import Path
import argparse
import csv
import gc
import os
import platform
import re
import resource
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "scalable_layout/witten_fixed_R6p06"
CACHE = OUT / "checkpoints"
RADII = [k/100 for k in range(500,606,5)] + [6.06]
MASSES = [k/8 for k in range(33)]


def masses_for(radius):
    """Finer resolution on the smaller balls, with 17 common directly measured masses."""
    return MASSES if radius <= 5.60 else MASSES[::2]


def write_rows(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    partial = path.with_suffix(".tmp")
    with partial.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def pressure():
    if platform.system() != "Darwin":
        return 100
    raw = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
    return int(re.search(r"(\d+)%", raw).group(1))


def memory_mib():
    factor = 1024**2 if platform.system()=="Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / factor


def guard():
    if memory_mib()>1050 or pressure()<12:
        raise SystemExit("Resource guard stopped the scan at a checkpoint")


def run_radius(radius):
    from threadpoolctl import threadpool_limits
    from r606_geometry import get_layout, match_old_readout, sample_hash
    from r606_solver import FieldSolver

    threadpool_limits(1)
    masses = masses_for(radius)
    t0 = time.monotonic()
    cx, probes, phases, meta = get_layout(radius)
    mdist = match_old_readout(cx, probes, radius)
    meta.update(source_sha256=sample_hash(probes["source_ids"]), old_geometry_max_distance=mdist)
    tag = f"{radius:.2f}"
    path = CACHE / f"fits_R{tag}.csv"
    rows = read_rows(path) if path.exists() else []
    old = {}
    if mdist is not None:
        historical = read_rows(BASE/"scalable_layout/witten_fields_R5p00_to_R5p50/results.csv")
        old = {float(r["mu"]):r for r in historical if float(r["R"])==radius and float(r["B_nT"])==0}
    for field in (0.,1.):
        seen = {float(row["mu"]) for row in rows if float(row["B_nT"])==field}
        if seen==set(masses):
            continue
        solver = FieldSolver(cx, phases, probes, field, radius, block_size=24, predictor_cache_mib=96)
        sentinel = None
        reuse = False
        if field==0 and set(old)==set(MASSES):
            sentinel = solver.fit(2.25)
            reuse = all(abs(sentinel[key]-float(old[2.25][key]))<2.e-9 for key in ("Delta","Delta_jackknife_stderr"))
            meta["archive_zero_max_sentinel_delta_error"]=abs(sentinel["Delta"]-float(old[2.25]["Delta"]))
        for i,mu in enumerate(masses):
            if mu in seen:
                continue
            if i%4==0:
                guard()
            if field==0 and mu==2.25 and sentinel is not None:
                row = sentinel
            elif reuse:
                row = old[mu].copy()
            else:
                row = solver.fit(mu)
            row.update(data_origin="matched_prior_zero" if reuse and mu!=2.25 else "direct",
                       rho_cut=meta["rho_cut"],boundary_fraction=meta["boundary_fraction"])
            rows.append(row)
            write_rows(path, rows)
        del solver
        gc.collect()
        print(f"R={tag} B={field:g} complete, {time.monotonic()-t0:.1f} s, peak {memory_mib():.0f} MiB",flush=True)
    meta.update(n_masses_per_field=len(masses),worker_cpu_seconds=time.process_time(),worker_seconds=time.monotonic()-t0,worker_peak_mib=memory_mib())
    write_rows(CACHE/f"shell_R{tag}.csv",[meta])


def collect():
    shells, rows = [], []
    for radius in RADII:
        tag = f"{radius:.2f}"
        marker = CACHE/f"shell_R{tag}.csv"
        if not marker.exists():
            break
        new = read_rows(CACHE/f"fits_R{tag}.csv")
        masses=masses_for(radius)
        if {(float(r["B_nT"]),float(r["mu"])) for r in new}!={(f,m) for f in (0.,1.) for m in masses} or len(new)!=2*len(masses):
            raise ValueError("Incomplete radius")
        rows.extend(new)
        shells.extend(read_rows(marker))
    if rows:
        write_rows(OUT/"results.csv",rows)
        write_rows(OUT/"shells.csv",shells)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius",type=float)
    args=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    if args.radius is not None:
        run_radius(args.radius)
    else:
        env=os.environ.copy()
        env.update(PYTHONPATH=os.pathsep.join(map(str,[BASE/".python-deps", BASE, BASE/"scalable_layout"])),
                   OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMBA_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",
                   MKL_NUM_THREADS="1",MPLBACKEND="Agg",MPLCONFIGDIR=str(BASE/".mpl-cache"))
        for radius in RADII:
            guard()
            if not (CACHE/f"shell_R{radius:.2f}.csv").exists():
                proc=subprocess.Popen([sys.executable,__file__,"--radius",str(radius)],env=env)
                try:
                    while proc.poll() is None:
                        if pressure()<12:
                            proc.terminate()
                            raise SystemExit("Stopped worker as system memory pressure rose")
                        try:
                            proc.wait(timeout=12)
                        except subprocess.TimeoutExpired:
                            pass
                    if proc.returncode:
                        raise SystemExit(proc.returncode)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()
            collect()
