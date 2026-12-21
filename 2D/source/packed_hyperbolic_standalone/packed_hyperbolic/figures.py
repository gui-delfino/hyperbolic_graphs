"""Render the three paper figures using the bundled or recomputed tables."""

import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from ._numerics import witten_reference
from .layout import DATA
from .magnetic import (SIZES as MAGNETIC_SIZES, FLUX_PER_NT,
                       response_table, fit_collapse, export_tables)

SIZES = (10001,282131)
COLORS = ("#008080","#444881")
MARKERS = ("o","s")
LABELS = tuple(rf"$N={size:,}$".replace(",", "{,}") for size in SIZES)


def table(name, results=None):
    path = Path(results)/name if results else DATA/name
    if not path.is_file():
        path = DATA/name
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def style():
    plt.rcParams.update({"font.family":"STIXGeneral","font.size":13,"font.weight":"normal",
        "mathtext.fontset":"stix","axes.labelsize":14,"axes.labelweight":"normal",
        "axes.linewidth":1.05,"svg.fonttype":"path","pdf.fonttype":42})


def axes_style(ax):
    ax.tick_params(top=True,right=True,direction="in",length=5,width=1.05,pad=5)
    ax.tick_params(which="minor",direction="in",top=True,right=True,length=2.5)
    ax.xaxis.label.set_math_fontfamily("cm")
    ax.yaxis.label.set_math_fontfamily("cm")
    ax.set_axisbelow(True)
    ax.grid(ls="--",color="#e7e7e7",lw=.85)


def zero_field(results):
    fig,ax = plt.subplots(figsize=(5.65,3.62))
    fig.subplots_adjust(left=.177,right=.972,bottom=.183,top=.955)
    mass = np.linspace(0.,4.,501)
    h2 = (np.sqrt(5.)-1.)/4
    ax.plot(mass,.5+np.sqrt(.25+mass/(5*h2)),ls="--",lw=1.35,color="#777777",label="continuum expression")
    ax.plot(mass,witten_reference(mass),lw=1.65,color="#b71f24",label="lattice correction")
    for index,size in enumerate(SIZES):
        rows = table(f"zero_field_N{size}.csv",results)
        ax.errorbar([float(r["m2_over_J"]) for r in rows],[float(r["delta"]) for r in rows],
            yerr=[float(r["source_jackknife_se"]) for r in rows],fmt=MARKERS[index],
            color=COLORS[index],mfc="none" if index==0 else COLORS[index],label=LABELS[index],
            ms=5.5 if index==0 else 3.5,capsize=2.,elinewidth=.8,zorder=3+index)
    ax.set(xlim=(0,4),ylim=(.94,2.245),xticks=np.arange(5),yticks=np.arange(1.,2.201,.2),
           xlabel=r"$m^2/J$",ylabel=r"$\Delta(m^2)$")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.1f}"))
    ax.legend(loc="upper left",fontsize=10.3,frameon=False,handlelength=1.9,labelspacing=.24)
    axes_style(ax)
    return fig


def fractional_shift(results):
    fit = fit_collapse(results)
    alpha = fit["alpha"]
    colors = ("#008080", "#c17b00", "#aa3e63", "#444881")
    markers = ("o", "^", "v", "s")
    fig,ax = plt.subplots(figsize=(7.45,4.8))
    fig.subplots_adjust(left=.13,right=.985,bottom=.145,top=.975)
    collapsed = []
    fields = []
    for index,size in enumerate(MAGNETIC_SIZES):
        rows = response_table(size,results)[1:]
        x,y,e = np.array([[float(r[k]) for k in
                          ("B_nT","max_abs_R_delta","paired_source_jackknife_se")] for r in rows]).T
        fields.extend(x)
        keep = [0]
        for j in range(1,len(x)-1):
            if np.log(x[j]/x[keep[-1]])>.11 and np.log(x[-1]/x[j])>.07:
                keep.append(j)
        if len(x)>1:
            keep.append(len(x)-1)
        ax.plot(x,y,color=colors[index],marker=markers[index],lw=1.4,ms=4.1,markevery=keep,
                label=rf"$N={size:,}$".replace(",", "{,}"))
        # On a log axis, omit a lower cap if a low-source diagnostic crosses zero.
        available = np.array([j for j in keep if y[j]>e[j]],dtype=np.intp)
        ax.errorbar(x[available],y[available],yerr=e[available],fmt="none",
                    color=colors[index],elinewidth=.8,capsize=2.)
        collapsed.append(((FLUX_PER_NT*x)**2*size**(2*alpha),y))
    ax.set(xscale="log",yscale="log",xlim=(.9*min(fields),1.115*max(fields)),ylim=(1e-8,.05),
           xticks=[.5,1,2,5,10,20,50,100,150],xlabel=r"$\mathcal{B}\,[\mathrm{nT}]$",
           ylabel=r"$R_N(\mathcal{B})$")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
    ax.xaxis.set_minor_locator(LogLocator(subs=(3,4,6,7,8,9)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="upper left",frameon=False,fontsize=12,handlelength=1.4)
    axes_style(ax)
    inset = ax.inset_axes([.625,.137,.355,.373],facecolor="white",zorder=5)
    for index,(z,y) in enumerate(collapsed):
        inset.plot(z,y,color=colors[index],marker=markers[index],lw=1.05,ms=3.)
    inset.set(xscale="log",yscale="log",
              xlim=(.8*min(z.min() for z,_ in collapsed),
                    1.25*max(z.max() for z,_ in collapsed)),ylim=(1e-8,.05))
    inset.set_xlabel(r"$(\mathfrak{a}^2\mathcal{B}/\Phi_0)^2N^{2\alpha}$",fontsize=12,labelpad=2)
    inset.set_ylabel(r"$R_N(\mathcal{B})$",fontsize=12,labelpad=1.5)
    inset.tick_params(labelsize=10,direction="in",top=True,right=True,pad=2)
    inset.grid(ls=":",color="#d4d4d4",lw=.7)
    inset.text(.045,.95,rf"$\alpha={alpha:.3f}\pm{fit['alpha_standard_error']:.3f}$",
               transform=inset.transAxes,ha="left",va="top",fontsize=10,
               bbox=dict(facecolor="white",edgecolor="#888888",alpha=.96,pad=2))
    return fig


def threshold(results):
    rows = table("thresholds.csv",results)
    radius,vertices,field = np.array([[float(r[k]) for k in
                                      ("radius","vertices","negative_at_mass4_nT")] for r in rows]).T
    growth,log_count = np.polyfit(radius,np.log(vertices),1)
    fig,axes = plt.subplots(1,2,figsize=(9.25,4.05),sharey=True)
    fig.subplots_adjust(left=.10,right=.975,bottom=.17,top=.765,wspace=.13)
    color,fit_color = "#9c3248","#303c47"
    panels = [
        (radius,"linear",r"$R$ (linear scale)",[7.5,8,8.5,9,9.5,10,10.5,11,11.5,12],(7.23,12.18)),
        (vertices,"log",r"System size $N$ (log scale)",[4000,10000,30000,90000,280000],(2800,390000)),
    ]
    for ax,(values,scale,xlabel,ticks,limits) in zip(axes,panels):
        ax.set(xscale=scale,yscale="log",xlim=limits,ylim=(5,850),xticks=ticks,
               yticks=[6,10,20,50,100,200,400,800],xlabel=xlabel)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}" if v>=1000 else f"{v:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        x = values if scale=="linear" else np.log(values)
        slope,intercept = np.polyfit(x,np.log(field),1)
        grid = np.linspace(x.min(),x.max(),300)
        ax.plot(grid if scale=="linear" else np.exp(grid),np.exp(intercept+slope*grid),
                ls="--",lw=1.3,color=fit_color)
        ax.scatter(values,field,c=color,s=21,zorder=3)
        text = (rf"$\mathcal{{B}}\propto\mathrm{{e}}^{{{slope:.3f}R}}$" if scale=="linear"
                else rf"$\mathcal{{B}}\propto N^{{{slope:.3f}}}$")
        ax.text(.08,.11,text,transform=ax.transAxes,fontsize=12,color=fit_color)
        axes_style(ax)
    axes[0].set_ylabel(r"$\mathcal{B}\,[\mathrm{nT}]$")
    fig.text(.54,.946,rf"$N\simeq {np.exp(log_count):.3f}\,\mathrm{{e}}^{{{growth:.4f}R}}$",
             ha="center",va="center",fontsize=16,color=fit_color)
    legend = [Line2D([],[],marker="o",ls="none",ms=5,color=color,label=r"Negative pair at $m^2/J=4$"),
              Line2D([],[],ls="--",lw=1.3,color=fit_color,label="Fit")]
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.54,.876),ncol=2,
               frameon=False,fontsize=11,handlelength=2.1)
    return fig


def render_all(directory, results=None):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    export_tables(directory, results)
    style()
    for stem,function in (("zero_field_witten",zero_field),("R_delta_vs_B",fractional_shift),
                          ("B_c_vs_radius_and_size",threshold)):
        fig = function(results)
        for ext in ("pdf","png","svg"):
            fig.savefig(directory/f"{stem}.{ext}",dpi=220,facecolor="white")
        plt.close(fig)
