"""Refit the size exponent and reproduce the figure from its CSV tables."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd
from scipy.constants import e, h
from scipy.stats import linregress, t

HERE = Path(__file__).resolve().parent
STEM = 'max_abs_Rdelta_vs_B_with_collapse_inset_3D'


def threshold_fit(rows):
    x = np.log(rows.N.to_numpy()/10000)
    low, high = rows.B_positive_through_nT.to_numpy(), rows.B_negative_by_nT.to_numpy()
    fit = linregress(x, np.log((low+high)/2))
    alpha = -fit.slope
    half_ci = t.ppf(.975, len(rows)-2)*fit.stderr
    coeff = -(x-x.mean())/np.sum((x-x.mean())**2)
    bounds = [coeff @ np.where(coeff >= 0, np.log(a), np.log(b)) for a,b in ((low,high),(high,low))]
    return dict(n_sizes=len(rows), N_min=int(rows.N.min()), N_max=int(rows.N.max()),
                alpha=alpha, alpha_ols_se=fit.stderr, alpha_ols_95pct=[alpha-half_ci,alpha+half_ci],
                alpha_range_from_field_brackets=bounds, R_squared=fit.rvalue**2,
                field_at_N10000_nT=np.exp(fit.intercept))


def collapse_spread(rows):
    curves = [g.sort_values('x') for _,g in rows[rows.B_nT > 0].groupby('N')]
    xs = np.geomspace(max(g.x.min() for g in curves), min(g.x.max() for g in curves), 101)
    log_y = np.array([np.interp(np.log(xs),np.log(g.x),np.log(g.Y)) for g in curves])
    ratio = np.exp(log_y.max(axis=0)-log_y.min(axis=0))
    return dict(x_common=[xs[0],xs[-1]], n_log_spaced=xs.size,
                median_highest_over_lowest_Y=float(np.median(ratio)),
                min_highest_over_lowest_Y=float(ratio.min()), max_highest_over_lowest_Y=float(ratio.max()))


def render(rows, alpha):
    colors = ('#008586','#bd7300','#b73e6c','#484887')
    markers = ('o','^','v','s')
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':14,
                         'axes.linewidth':1.05,'pdf.fonttype':42,'savefig.facecolor':'white'})
    fig, ax = plt.subplots(figsize=(8.4,5.55))
    fig.subplots_adjust(left=.135,right=.978,bottom=.146,top=.975)
    inset = ax.inset_axes([.555,.113,.421,.37], zorder=6)
    for panel in (ax,inset):
        panel.set(xscale='log',yscale='log')
        panel.tick_params(which='both',direction='in',top=True,right=True)
        panel.tick_params(which='major',length=5)
        panel.tick_params(which='minor',length=2.6)
        panel.set_axisbelow(True)
    for (n,frame),color,symbol in zip(rows.groupby('N',sort=True),colors,markers):
        g=frame[frame.B_nT>0].sort_values('B_nT')
        assert (g.Y>g.Y_se).all()
        style=dict(color=color,marker=symbol,lw=1.6,ms=4.6,elinewidth=.85,capsize=2.2)
        number = f'{n:,}'.replace(',', '{,}')
        ax.errorbar(g.B_nT,g.Y,yerr=g.Y_se,label=rf'$|V|={number}$',**style)
        inset.errorbar(g.x,g.Y,yerr=g.Y_se,color=color,marker=symbol,lw=1.05,ms=2.7,
                       elinewidth=.55,capsize=.75)
    ax.set(xlim=(.045,12),ylim=(1e-7,1.65e-2),xlabel=r'$\mathcal{B}\,[\mathrm{nT}]$',
           ylabel=r'$\underset{m^2}{\mathrm{max}}\,|R_\Delta(m^2,\mathcal{B})|$')
    ax.xaxis.set_major_locator(FixedLocator([.05,.1,.2,.5,1,2,5,10]))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=8))
    ax.set_xlabel(ax.get_xlabel(),fontsize=19,labelpad=5)
    ax.set_ylabel(ax.get_ylabel(),fontsize=18,labelpad=6)
    ax.grid(which='major',color='#dedede',ls='--',lw=.8)
    ax.legend(loc='upper left',frameon=False,numpoints=1,fontsize=13.2,labelspacing=.17,
              handlelength=1.6,handletextpad=.55,borderpad=.25)
    inset.grid(which='major',color='#aaa',ls=':',lw=.75)
    inset.tick_params(labelsize=10.5,pad=1.9)
    inset.xaxis.set_major_locator(LogLocator(base=10,numticks=7))
    inset.yaxis.set_major_locator(LogLocator(base=10,numticks=7))
    inset.set_xlabel(r'$(A_{□}\mathcal{B}/\Phi_0)^2 N^{2\alpha_{\rm 3D}}$',fontsize=13,labelpad=.6)
    inset.set_ylabel(r'$Y_N$',fontsize=13,labelpad=.6)
    inset.text(.04,.955,rf'$\alpha_{{\rm 3D}}={alpha:.3f}$',transform=inset.transAxes,
               va='top',fontsize=12.5)
    for ext in ('pdf','png'):
        fig.savefig(HERE/f'{STEM}.{ext}',dpi=260)
    plt.close(fig)


def main():
    rows = pd.read_csv(HERE/'field_summary.csv')
    geom = pd.read_csv(HERE/'geometry.csv').set_index('N')
    thresholds = pd.read_csv(HERE/'thresholds.csv')
    fit = threshold_fit(thresholds)
    alpha = fit['alpha']
    phi0 = h/(2*e)
    area = rows.N.map(geom.A_plaq_reference_um2)
    assert area.nunique() == 1 and not area.isna().any()
    rows['x'] = (area*1e-12*rows.B_nT*1e-9/phi0)**2 * np.float_power(rows.N,2*alpha)
    results = dict(threshold_fit=fit, plotted_sizes_fit=threshold_fit(thresholds[thresholds.N.isin(geom.index)]),
                   phi0_Wb=phi0, common_reference_area_um2=area.iloc[0].item(),
                   collapse=collapse_spread(rows))
    rows.to_csv(HERE/'field_summary.csv',index=False)
    (HERE/'collapse_fit.json').write_text(json.dumps(results,indent=2)+'\n')
    render(rows,alpha)


if __name__ == '__main__':
    main()
