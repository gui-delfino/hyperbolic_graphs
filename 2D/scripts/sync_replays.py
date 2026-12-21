#!/usr/bin/env python3
"""Promote all four complete GIG solver replays to the canonical plot tables."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source/packed_hyperbolic_standalone'
sys.path.insert(0,str(SOURCE))
from packed_hyperbolic.layout import DATA, compactify
from packed_hyperbolic.magnetic import SIZES, export_tables, response_table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'data/replays')
    args=parser.parse_args()
    graph_hash=hashlib.sha256((DATA/'reference_graph.npz').read_bytes()).hexdigest()
    canonical_replays=ROOT/'data/replays'
    canonical_replays.mkdir(parents=True,exist_ok=True)
    manifest={}
    for n in SIZES:
        paths={kind:args.results/f'{kind}_N{n}.{suffix}'
            for kind,suffix in [('shift','csv'),('zero_field','csv'),('fits','csv'),('fit_metadata','json')]}
        for path in paths.values():
            if not path.is_file():raise FileNotFoundError(path)
        info=json.loads(paths['fit_metadata'].read_text())
        layout=compactify(info['radius'])
        if (layout.vertices!=n or info['reference_graph_sha256']!=graph_hash or
            info['slot_sha256']!=hashlib.sha256(layout.slot_um.astype('<i4').tobytes()).hexdigest()):
            raise ValueError(f'GIG geometry provenance mismatch for N={n}')
        if info['sources']!=512 or len(info['masses'])!=17:
            raise ValueError(f'Expected the complete 512-source, 17-mass run for N={n}')
        response=response_table(n,args.results)
        with paths['fits'].open() as f:fits=list(csv.DictReader(f))
        fields=[float(r['B_nT']) for r in response]
        if fields!=info['field_nT'] or len(fits)!=len(fields)*17:
            raise ValueError(f'Incomplete field/mass grid for N={n}')
        for row in response:
            field=float(row['B_nT'])
            batch=[r for r in fits if float(r['B_nT'])==field]
            if len(batch)!=17 or sorted(float(r['m2_over_J']) for r in batch)!=info['masses']:
                raise ValueError(f'Incorrect mass grid for N={n}, field={field}')
            actual=max(abs(float(r['R_delta'])) for r in batch)
            if not np.isclose(actual,float(row['max_abs_R_delta']),rtol=1e-12,atol=1e-15):
                raise ValueError(f'Response disagrees with per-mass fits for N={n}')
        for kind in ['shift','zero_field']:
            shutil.copyfile(paths[kind],DATA/f'{kind}_N{n}.csv')
        if args.results.resolve()!=canonical_replays.resolve():
            for path in paths.values():
                shutil.copyfile(path,canonical_replays/path.name)
        manifest[str(n)]=dict(vertices=n,reference_graph_sha256=graph_hash,
            slot_sha256=info['slot_sha256'],sources=512,masses=17,fields=len(fields),
            files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()})
    (ROOT/'data/replays/replay_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    fit=export_tables(ROOT/'data')
    print(f'Synchronized four complete GIG replays; collapse alpha={fit["alpha"]:.9f}')


if __name__=='__main__':main()
