"""Export physical slots together with vertex geometry, junctions, and elementary faces."""
import argparse
import csv
from pathlib import Path
import numpy as np
from verify import layer
from strict_loop_radius_scan import digest

def export(source, out):
    with np.load(source) as data:
        ids = data['master_ids']
        slots = data['slots']
        endpoint = float(data['endpoint'])
    cx, expected, _, _ = layer(endpoint)
    np.testing.assert_array_equal(ids, expected)
    for side in (cx['rows0'], cx['cols0']):
        np.testing.assert_array_equal(np.sort(slots[side]), np.arange(len(side)))
    out.mkdir(parents=True, exist_ok=True)
    checksum = digest(ids, cx['parity'], slots)
    np.savez_compressed(out/'wire_layout.npz', master_ids=ids, slots=slots, endpoint=endpoint,
                        parity=cx['parity'], rho=cx['ball'].rho, X=cx['X'],
                        edge_row_master_id=ids[cx['edge_u']], edge_column_master_id=ids[cx['edge_v']],
                        master_face_ids=ids[cx['F']], spacing_um=1.,
                        sha256_vertex_parity_slot=checksum, source=source.name)
    with (out/'wire_slots.csv').open('w', newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['master_vertex_id','wire_axis','slot_index','coordinate_um','rho'])
        for vertex,side,slot,rho in zip(ids,cx['parity'],slots,cx['ball'].rho):
            writer.writerow([vertex,'row' if side==0 else 'column',slot,slot,format(rho,'.14g')])
    with (out/'junctions.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['row_master_id','column_master_id','row_slot','column_slot','vertex_pair_birth_rho'])
        for u, v in zip(cx['edge_u'], cx['edge_v']):
            writer.writerow([ids[u], ids[v], slots[u], slots[v], format(max(cx['ball'].rho[u],cx['ball'].rho[v]),'.14g')])
    print(f'{cx["n"]} vertices, {len(cx["edge_u"])} junctions, SHA-256 {checksum}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args()
    export(args.source,args.out)
