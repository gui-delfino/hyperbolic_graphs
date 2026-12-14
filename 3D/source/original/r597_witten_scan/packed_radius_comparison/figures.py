"""Paper figures for the paired 3D radii, using the original 2D typography and palette."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

from compare import OUT, SCAN, ROOT, MASS, RADII, fields
from compute_three_magnetic_figures import h3_lattice_delta

TWO_D=ROOT/'boundary_45_layout'/'wire_limit_64400'
sys.path.insert(0,str(TWO_D))
from paper_plots import paper_axes

PDF_DIR=ROOT/'output'/'pdf'/'packed_3d_radius_comparison'
COLORS=('#008080','#444881')
MARKERS=('o','s')


def save(fig,name,title,out=OUT,pdf_dir=PDF_DIR):
    pdf_dir.mkdir(parents=True,exist_ok=True)
    fig.savefig(pdf_dir/(name+'.pdf'),metadata={'Title':title},facecolor='white')
    fig.savefig(out/(name+'.png'),dpi=240,facecolor='white')
    plt.close(fig)


def witten(devices,*,radii=RADII,out=OUT,pdf_dir=PDF_DIR,include_fourth_order=False):
    fig,ax=paper_axes()
    fig.subplots_adjust(top=.955)
    grid=np.linspace(0,4,501)
    ax.plot(grid,h3_lattice_delta(grid,0),ls='--',color='#777777',lw=1.35,label='continuum expression')
    label=r'lattice through $h^2$' if include_fourth_order else 'lattice correction'
    ax.plot(grid,h3_lattice_delta(grid,1),color='#b71f24',lw=1.65,label=label)
    if include_fourth_order:
        ax.plot(grid,h3_lattice_delta(grid,2),color='#8b571f',ls='-.',lw=1.55,
                label=r'isotropic lattice through $h^4$')
    frames=[]
    for i,r in enumerate(radii):
        archive=pd.read_csv(SCAN/'zero'/f'R{r:.2f}.csv').sort_values('mu')
        assert archive.status.eq('positive_fit').all() and archive.B_nT.eq(0).all()
        np.testing.assert_array_equal(archive.mu,np.arange(33)/8)
        np.testing.assert_allclose(archive.Delta_Witten,h3_lattice_delta(archive.mu,1),atol=1e-12,rtol=0)
        assert archive.n_vertices.eq(devices[str(r)]['wires']).all()
        table=archive[['R','n_vertices','mu','Delta','Delta_jackknife_stderr','Delta_Witten','n_sources','n_targets']].copy()
        table['Delta_continuum']=h3_lattice_delta(table.mu,0)
        if include_fourth_order:
            table['Delta_Witten_isotropic_h4']=h3_lattice_delta(table.mu,2)
        table['displayed']=(np.arange(len(table))%2==0)
        frames.append(table)
        plotted=table[table.displayed]
        count = format(devices[str(r)]['wires'], ',').replace(',', '{,}')
        ax.errorbar(plotted.mu,plotted.Delta,yerr=plotted.Delta_jackknife_stderr,fmt=MARKERS[i],
            mfc='none' if i==0 else COLORS[i],mec=COLORS[i],mew=1.,color=COLORS[i],
            ms=5.5 if i==0 else 3.5,elinewidth=.8,capsize=2,
            label=rf'$|V|={count}$',zorder=3+i)
    ax.set(xlim=(-.06,4.06),ylim=(1.976,2.493),xticks=np.arange(5),yticks=np.arange(2,2.41,.1),
           xlabel=r'$m^2/J$',ylabel=r'$\Delta(m^2)$')
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.legend(loc='upper left',fontsize=10.3,frameon=False,handlelength=1.9,labelspacing=.24)
    pd.concat(frames).to_csv(out/'witten_data.csv',index=False)
    save(fig,'witten_zero_field','Zero-field Witten relation on two 3D hyperbolic balls',out,pdf_dir)


def shift(devices):
    data=pd.DataFrame([json.loads(f.read_text()) for f in (OUT/'parts').glob('*.json')]).sort_values(['R','B_nT'])
    for r in RADII:
        np.testing.assert_array_equal(data[data.R==r].B_nT,fields(r,devices[str(r)]['positive_through_nT']))
    data.to_csv(OUT/'fixed_mass_field_scan.csv',index=False)
    draw_shift(data,devices,RADII,OUT,PDF_DIR,14.)


def draw_shift(data,devices,radii,out,pdf_dir,xmax):
    fig,ax=paper_axes()
    fig.subplots_adjust(top=.943,right=.958)
    assert data.mu.eq(MASS).all()
    for i,r in enumerate(radii):
        info=devices[str(r)]
        group=data[data.R==r]
        assert np.isclose(group.B_nT.max(),info['positive_through_nT'])
        zero=group.iloc[0]
        archive=pd.read_csv(SCAN/'zero'/f'R{r:.2f}.csv')
        archived_zero=archive.loc[archive.mu==MASS,'Delta'].item()
        assert abs(zero.Delta-archived_zero)<1e-9
        np.testing.assert_allclose(group.R_delta,(group.Delta-zero.Delta)/zero.Delta,rtol=0,atol=1e-13)
        assert group.status.eq('positive_fit').all() and group.min_G.gt(0).all()
        points=group[group.B_nT>0]
        assert (points.R_delta>points.R_delta_paired_se).all()
        ax.plot(points.B_nT,points.R_delta,color=COLORS[i],lw=1.4,marker=MARKERS[i],ms=3.5,
                label=f"System size = {info['wires']:,}")
        ax.errorbar(points.B_nT,points.R_delta,yerr=points.R_delta_paired_se,fmt='none',
                    color=COLORS[i],elinewidth=.8,capsize=2)
    ax.axvspan(devices[str(radii[0])]['negative_by_nT'],xmax,color='#c5c5c5',lw=0)
    ax.set(xscale='log',yscale='log',xlim=(.044,xmax),ylim=(4e-8,9e-3),
           xticks=[.05,.1,.2,.5,1,2,5,10],xlabel=r'$\mathcal{B}\;[\mathrm{nT}]$',
           ylabel=r'$R_\Delta(m^2=2.25J,\,\mathcal{B})$')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.xaxis.set_minor_locator(LogLocator(subs=(3,4,6,7,8,9)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=8))
    ax.tick_params(which='minor',direction='in',top=True,right=True,length=2.5)
    ax.legend(loc='lower right',frameon=False,fontsize=11,handlelength=2.1)
    save(fig,'fractional_shift_fixed_mass','Signed fractional change of the 3D boundary exponent at fixed mass',out,pdf_dir)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figure',choices=['witten','shift'])
    args=parser.parse_args()
    devices=json.loads((OUT/'devices.json').read_text())
    (witten if args.figure=='witten' else shift)(devices)
