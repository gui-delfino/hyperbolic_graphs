"""Render the two system comparisons and the small system's map to its first sign change."""
import argparse
import json

import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

from scan import OUT, SCAN, SMALL, LARGE, MASS, MASSES, PREVIOUS, field_grids
from figures import witten, paper_axes, COLORS, MARKERS, save
from max_shift import field_grid
from color_map import render

PDF_DIR = SCAN.parent/'output'/'pdf'/'packed_3d_9737_and_55697'


def draw_max_shift(devices):
    data = pd.read_csv(OUT/'max_fractional_shift.csv')
    fig, ax = paper_axes()
    fig.subplots_adjust(left=.18, top=.953, right=.966)
    for i, r in enumerate((SMALL, LARGE)):
        group = data[data.R == r].sort_values('B_nT')
        np.testing.assert_allclose(group.B_nT, field_grid(r), rtol=0, atol=1e-12)
        assert group.n_masses.eq(len(MASSES)).all()
        assert group.iloc[0].max_abs_R_delta == group.iloc[0].paired_source_jackknife_se == 0
        points = group[group.B_nT > 0]
        assert (points.max_abs_R_delta > points.paired_source_jackknife_se).all()
        count = format(devices[str(r)]['wires'], ',').replace(',', '{,}')
        ax.errorbar(points.B_nT, points.max_abs_R_delta, yerr=points.paired_source_jackknife_se,
                    color=COLORS[i], marker=MARKERS[i], lw=1.4, ms=3.5, elinewidth=.8,
                    capsize=2, label=rf'$|V|={count}$')
    xmax = 11.5
    small_limit = devices[str(SMALL)]['limits']['4.0']
    ax.axvspan(small_limit['negative_by_nT'], xmax, color='#c5c5c5', lw=0)
    ax.set(xscale='log', yscale='log', xlim=(.044, xmax), ylim=(1e-7, 1.35e-2),
           xticks=[.05, .1, .2, .5, 1, 2, 5, 10], xlabel=r'$\mathcal{B}\;[\mathrm{nT}]$',
           ylabel=r'$\max_{m^2}\,|R_\Delta(m^2,\mathcal{B})|$')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.xaxis.set_minor_locator(LogLocator(subs=(3, 4, 6, 7, 8, 9)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.tick_params(which='minor', direction='in', top=True, right=True, length=2.5)
    ax.legend(loc='lower right', frameon=False, fontsize=11, handlelength=2.1)
    save(fig, 'max_fractional_shift', 'Maximum fractional change of the 3D boundary exponent',
         OUT, PDF_DIR)


def plot(figure):
    meta = json.loads((OUT/'devices.json').read_text())
    small = meta['small']
    devices = {str(SMALL):dict(small,**small['limits'][str(MASS)]),str(LARGE):meta['large']}
    radii = (SMALL,LARGE)
    if figure in ('all','witten'):
        witten(devices,radii=radii,out=OUT,pdf_dir=PDF_DIR,include_fourth_order=True)
    if figure=='witten':
        return
    draw_max_shift(devices)
    if figure == 'shift':
        return
    map_fields, shift_fields = field_grids(meta)
    data = pd.read_csv(OUT/'fixed_mass_field_scan.csv').sort_values(['R','B_nT'])
    np.testing.assert_array_equal(data[data.R==SMALL].B_nT,shift_fields)
    original = pd.read_csv(PREVIOUS/'fixed_mass_field_scan.csv')
    old = original[original.R==LARGE].sort_values('B_nT')
    unchanged = data[data.R==LARGE]
    for key in ('mu','B_nT','Delta','R_delta','R_delta_paired_se'):
        np.testing.assert_allclose(unchanged[key],old[key],rtol=1e-13,atol=1e-15)
    grid = pd.read_csv(OUT/'compact_delta_mass_field.csv').set_index(['B_nT','mu'],verify_integrity=True)
    assert grid.index.equals(pd.MultiIndex.from_product([map_fields,MASSES],names=['B_nT','mu']))
    assert grid.min_G.gt(0).all() and grid.n_targets.eq(small['boundary_sites']).all()
    assert grid.n_sources.eq(1024).all() and grid.n_pairs.eq(1024*(small['boundary_sites']-1)).all()
    overlap = np.intersect1d(map_fields,shift_fields)
    np.testing.assert_allclose(grid.xs(MASS,level='mu').loc[overlap,'Delta'],
                               data[data.R==SMALL].set_index('B_nT').loc[overlap,'Delta'],atol=1e-12,rtol=0)
    limit = small['limits']['4.0']
    assert grid.index.get_level_values('B_nT').max()==limit['positive_through_nT']
    assert limit['witness']['inverse_upper']<0
    render(grid,out=OUT,pdf_dir=PDF_DIR,name='compact_R5p10_delta_mass_field',
           negative_point=(4.,limit['negative_by_nT']))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('figure',choices=['witten','shift','all'],default='all',nargs='?')
    plot(p.parse_args().figure)
