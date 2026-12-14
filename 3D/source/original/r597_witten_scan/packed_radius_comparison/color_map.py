"""Absolute boundary exponent on the compact R=5 layout, in the fixed-reference Gaussian model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import patheffects, pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare import OUT, SCAN, ROOT, MASS, get_case, readout, sample_hash, FieldSolver

FIELDS = np.arange(41)/8
MASSES = np.arange(33)/8
NAME = 'compact_R5_delta_mass_field'
PDF_DIR = ROOT/'output'/'pdf'/'packed_3d_radius_comparison'
CSV = OUT/(NAME+'.csv')


def compute_group(fields):
    c, phase, error = get_case(5.)
    p = readout(c,5.)
    archive = pd.read_csv(SCAN/'zero'/'R5.00.csv')
    for key, subset in [('source_sha256','source_ids'),('target_sha256','ids')]:
        assert archive[key].eq(sample_hash(p[subset])).all()
    assert FIELDS[-1]*(max(abs(phase))+error)<np.pi/2
    rows = []
    order = None
    for field in fields:
        solver = FieldSolver(c,phase,p,field,5.,block_size=48,predictor_cache_mib=64)
        solver.elimination_order = order
        for mu in MASSES:
            result = solver.fit(mu)
            assert result['status']=='positive_fit'
            rows.append({key:result[key] for key in (
                'R','B_nT','mu','Delta','Delta_jackknife_stderr','n_sources','n_targets',
                'n_pairs','min_G','linear_residual','reciprocity_error')})
        order = solver.elimination_order
        print(f'Completed {field:g} nT for 33 masses',flush=True)
    return rows


def limited_group(fields):
    with threadpool_limits(1):
        return compute_group(fields)


def validate(frame):
    expected = pd.MultiIndex.from_product([FIELDS,MASSES],names=['B_nT','mu'])
    table = frame.set_index(['B_nT','mu'],verify_integrity=True).sort_index()
    assert table.index.equals(expected)
    assert table.n_sources.eq(1024).all() and table.n_targets.eq(6662).all()
    assert table.n_pairs.eq(1024*6661).all() and table.min_G.gt(0).all()
    zero = pd.read_csv(SCAN/'zero'/'R5.00.csv').set_index('mu').sort_index()
    for key in ['Delta','Delta_jackknife_stderr']:
        np.testing.assert_allclose(table.loc[0.,key],zero[key],rtol=0,atol=2e-10)
    past = pd.read_csv(OUT/'fixed_mass_field_scan.csv')
    past = past[(past.R==5.) & past.B_nT.isin(FIELDS)].set_index('B_nT').sort_index()
    assert {0.,1.,5.}.issubset(past.index)
    np.testing.assert_allclose(table.xs(MASS,level='mu').loc[past.index,'Delta'],
                               past.Delta,rtol=0,atol=2e-10)
    return table


def render(table,*,out=OUT,pdf_dir=PDF_DIR,name=NAME,negative_point=None):
    grid = table.Delta.unstack('mu')
    fields, masses, values = grid.index.to_numpy(), grid.columns.to_numpy(), grid.to_numpy()
    assert np.all(np.isfinite(values))
    low = np.floor(values.min()*20)/20
    high = np.ceil(values.max()*20)/20
    radius = table.R.unique().item()
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,
                         'axes.labelsize':12,'pdf.fonttype':42})
    fig, ax = plt.subplots(figsize=(5.7,3.8),layout='constrained')
    ticks = np.arange(round(20*low),round(20*high)+1)/20.
    levels = ticks[(ticks>values.min()) & (ticks<values.max())]
    fill = ax.contourf(masses,fields,values,levels=np.linspace(low,high,201),cmap='viridis',zorder=0)
    ax.set_rasterization_zorder(.5)
    contours = ax.contour(masses,fields,values,levels=levels,colors='black',linewidths=.72)
    label_positions = []
    for i,level in enumerate(levels):
        idx = np.argmin(abs(fields-fields[-1]*(.65 if i==0 else .80)))
        b, slice_values = fields[idx], values[idx]
        assert np.all(np.diff(slice_values)>0)
        if slice_values[0]<=level<=slice_values[-1]:
            label_positions.append((float(np.interp(level,slice_values,masses)),b))
    labels = ax.clabel(contours,fmt='%.2f',manual=label_positions,inline=True,inline_spacing=4,fontsize=8.4)
    for label in labels:
        label.set_path_effects([patheffects.withStroke(linewidth=1.8,foreground='white')])
        label.set_zorder(5)
    ax.axvline(MASS,color='#d92020',ls='--',lw=1.2,zorder=3)
    top = fields[-1] if negative_point is None else negative_point[1]
    ax.set(xlim=(0,4),ylim=(0,top),xticks=np.arange(0,4.1,.5),
           yticks=np.arange(0,top+.001,2 if top>6 else 1),
           xlabel=r'$m^2/J$',ylabel=r'$\mathcal{B}\;[\mathrm{nT}]$')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(which='both',top=True,right=True,direction='in')
    if negative_point is not None:
        mu, field = negative_point
        ax.plot(mu,field,marker='X',markersize=7,mec='white',mew=.65,
                color='#a82626',clip_on=False,zorder=6)
        ax.set_title(fr'Negative boundary pair at $m^2/J={mu:g}$, $\mathcal{{B}}={field:.4f}$ nT',
                     loc='right',fontsize=9.5,pad=9)
    bar = fig.colorbar(fill,ax=ax,pad=.03,ticks=ticks,
                       format=FormatStrFormatter('%.2f'))
    bar.set_label(r'$\Delta(m^2,\mathcal{B})$')
    pdf_dir.mkdir(parents=True,exist_ok=True)
    fig.savefig(pdf_dir/(name+'.pdf'),dpi=350,
                metadata={'Title':f'Boundary dimension on the compact R={radius:g} wire layout'})
    fig.savefig(out/(name+'.png'),dpi=300)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only',action='store_true')
    args = parser.parse_args()
    if args.plot_only:
        table = validate(pd.read_csv(CSV))
    else:
        with ProcessPoolExecutor(max_workers=4) as pool:
            batches = list(pool.map(limited_group,[FIELDS[i::4] for i in range(4)]))
        table = validate(pd.DataFrame([row for batch in batches for row in batch]))
        table.to_csv(CSV)
    render(table)
    print('Reference slice at m²/J=2.25:')
    print(table.xs(MASS,level='mu').loc[[0.,1.,5.],['Delta','min_G']])
