"""Recheck threshold brackets and export the physical face areas and fixed readouts."""
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.constants import h, e
from threadpoolctl import threadpool_limits

from scan import OUT, SCAN, RADII, MASSES, certificate, layout, readout, sample_hash, project

sys.path.insert(0, str(SCAN/'packed_radius_thresholds'))
from thresholds import run as check_threshold


def verify_thresholds():
    shells = pd.read_csv(SCAN/'shells.csv')
    records = []
    for _, shell in shells.iterrows():
        old = certificate(float(shell.R))
        new = check_threshold(shell)
        for key in ('vertices','boundary_sites','positive_through_nT','negative_by_nT','witness_mu'):
            assert new[key] == old[key]
        assert new['mass_zero_lambda_lower'] > 0 and new['details']['witness']['inverse_upper'] < 0
        # At the stored lower endpoint the entire mass and field rectangle is certified.
        records.append(dict(R=shell.R, N=new['vertices'], boundary_vertices=new['boundary_sites'],
                            B_positive_through_nT=new['positive_through_nT'],
                            B_negative_by_nT=new['negative_by_nT'], m2_over_J=new['witness_mu'],
                            witness_i_master=new['i_master'], witness_j_master=new['j_master'],
                            inverse_witness_upper=new['details']['witness']['inverse_upper'],
                            min_hessian_eigenvalue_bound=new['mass_zero_lambda_lower']))
    table = pd.DataFrame(records).sort_values('N')
    assert len(table) == table.N.nunique() and len(table) >= len(RADII)
    table.to_csv(OUT/'thresholds.csv', index=False)


def export_layouts():
    cases, faces, arrays = [], [], {}
    for r in RADII:
        c, slots = layout(r)
        rec = certificate(r)
        p = readout(c, r)
        u, v, f = c['edge_u'], c['edge_v'], c['F']
        area = (slots[f[:,1]]-slots[f[:,0]])*(slots[f[:,3]]-slots[f[:,2]])
        assert abs(area).min() > 0
        a, err = project(c, slots)
        edge = sparse.csr_matrix((np.arange(len(u))+1, (u,v)), shape=c['A'].shape)
        face_edges = np.column_stack([edge[f[:,i],f[:,j]].A1-1 for i,j in ((0,2),(0,3),(1,3),(1,2))])
        assert face_edges.min() >= 0
        stokes = np.max(abs(a[face_edges] @ np.array([1,-1,1,-1])-area*2*np.pi*1e-21/(h/(2*e))))
        assert stokes < 4*err + 1e-12
        boundary = p['ids']
        np.testing.assert_array_equal(np.sort(boundary), np.flatnonzero(c['rho'] >= rec['rho_cut']))
        n = c['n']
        for name, values in [('master_ids', c['ids']), ('parity',c['parity']), ('slots_um',slots),
                             ('edge_u',u), ('edge_v',v), ('phase_per_nT',a), ('X',c['X']),
                             ('source_local', p['source_ids']), ('boundary_local',boundary)]:
            arrays[f'N{n}_{name}'] = values
        ids = c['ids'][f]
        faces.append(pd.DataFrame(dict(N=n,face=np.arange(len(f)),row0_master=ids[:,0],
                            row1_master=ids[:,1],col0_master=ids[:,2],col1_master=ids[:,3],
                            signed_projected_area_um2=area)))
        cases.append(dict(N=n,R=r,boundary_vertices=len(boundary),rho_outer=rec['rho_cut'],
                          boundary_fraction=len(boundary)/n, sources=len(p['source_ids']),
                          ordered_pairs=len(p['source_ids'])*(len(boundary)-1),edges=len(u),
                          field_direction='+z (normal to planar physical wires)',pitch_um=1,
                          A_plaq_reference_um2=1, graph_plaquettes=len(f),
                          abs_area_min_um2=int(abs(area).min()),abs_area_median_um2=float(np.median(abs(area))),
                          abs_area_mean_um2=float(np.mean(abs(area))),abs_area_max_um2=int(abs(area).max()),
                          max_face_flux_error_rad_per_nT=stokes, mass_grid='0:0.125:4',
                          B_positive_through_nT=rec['positive_through_nT'],B_negative_by_nT=rec['negative_by_nT'],
                          source_sha256=sample_hash(p['source_ids']),target_sha256=sample_hash(boundary),
                          packed_slots_sha256=sample_hash(slots)))
    pd.DataFrame(cases).to_csv(OUT/'geometry.csv',index=False)
    pd.concat(faces, ignore_index=True).to_csv(OUT/'plaquettes.csv.gz',index=False)
    np.savez_compressed(OUT/'layouts_and_samples.npz', **arrays)


if __name__ == '__main__':
    with threadpool_limits(1):
        export_layouts()
        verify_thresholds()
