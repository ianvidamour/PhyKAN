"""Rebuild the report figures from the error of each fitted network."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

ROOT = Path(__file__).resolve().parent
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
    "axes.spines.top":False, "axes.spines.bottom":False,
    "axes.spines.left":False, "axes.spines.right":False,
    "axes.axisbelow":True, "lines.scale_dashes":False,
    "lines.solid_capstyle":"round", "figure.facecolor":"white",
})
ink, grey = "#142D40", "#344D60"
style = {
    "plain": ("No normalisation", "#1B273B", "o", (0,(9,2,2,2))),
    "standard": ("Standard BN", "#0064BC", "s", (0,(3,2))),
    "learned": ("Learned from 0.197", "#8C329F", "^", (0,(8,3))),
    "fixed": ("Fixed at 0.197", "#007348", "D", "-"),
}
names = {"cosine":"Cosine map", "arm":"Three-link arm", "friedman":"Friedman 1",
         "wave":"Two-cycle sine", "bump":"Localised peak", "feedback":"Four inputs"}


def grid(ax):
    ax.grid(axis="y", color="#CCD9E2", lw=.6)
    ax.grid(axis="x", color="#DEE5EA", lw=.5, ls=":")
    ax.tick_params(length=0, labelsize=8.1, colors=grey, pad=3)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.5g}"))


def draw(ax, values, colour, mark, line, alpha=.2, every=1):
    # Each row gives the 25th, 50th and 75th percentiles across independent fits.
    x = values.index.to_numpy()
    lo, mid, hi = values.to_numpy().T
    ax.fill_between(x, lo, hi, color=colour, alpha=alpha, lw=0)
    ax.plot(x, mid, color=colour, marker=mark, ls=line, lw=2.15, ms=6.1,
            markevery=every, mec="white", mew=.65, zorder=4)


def learning():
    df = pd.read_csv(ROOT / "data/learning.csv")
    fig, ax = plt.subplots(figsize=(6.85, 2.10))
    fig.subplots_adjust(left=.114, bottom=.215, top=.954, right=.795)
    ax.set_yscale("log")
    ax.set_ylim(.0015, 3.3)
    ax.set_yticks([.002, .01, .1, 1])
    ax.set_xlim(-15, 1015)
    ax.set_xticks(np.arange(0,1001,200))
    grid(ax)
    ax.set_xlabel("Adam updates", weight="bold", color=ink)
    ax.set_ylabel("Test MSE", weight="bold", color=ink)
    for depth, c, marker, line in [(2, "#A44300", "s", (0,(8,3))), (12, ink, "o", "-")]:
        d = df[(df.depth == depth) & (df["mode"] == "plain")]
        q = d.groupby("update").mse.quantile([.25,.5,.75]).unstack()
        assert (d.groupby("update").size() == 32).all()
        draw(ax, q, c, marker, line, every=2)
        final = q.loc[1000, .5]
        ax.text(1.026, final, f"{depth} layers\n{final:.6f}", color=c,
                transform=ax.get_yaxis_transform(), va="center", weight="bold", linespacing=1.4)
    fig.savefig(ROOT/"figures"/"learning.pdf")
    plt.close(fig)


def benchmark(screen):
    file = "four_methods" if screen else "common_rate"
    methods = list(style) if screen else ["learned","fixed"]
    df = pd.read_csv(ROOT/f"data/{file}.csv")
    grouping = ["task","filters","depth","mode"]
    assert (df.groupby(grouping).size()==(32 if screen else 100)).all()
    q = df.groupby(grouping).test_mse.quantile([.25,.5,.75]).unstack()
    fig, axes = plt.subplots(3,3,figsize=(7.10,4.87))
    fig.subplots_adjust(left=.084,right=.985,bottom=.095,top=.846,hspace=.65,wspace=.45)
    keys = list(names)
    for row, (tasks,k) in enumerate([(keys[:3],2),(keys[:3],6),(keys[3:],2)]):
        for task,ax in zip(tasks, axes[row]):
            data = q.loc[task]
            if screen:
                ax.set_yscale("log")
                lo, hi = data[.25].min()*.64, data[.75].max()*1.42
                ax.set_ylim(lo, hi)
                ax.set_yticks([v for v in (.0001, .001, .01, .1, 1) if lo < v < hi])
            else:
                ax.set_ylim(0, data[.75].max()*1.12)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1,2,2.5,5,10]))
            grid(ax)
            ax.set_title(f"{names[task]}  ·  {k} filters", loc="left", pad=4.3, fontsize=8.9,
                         color=ink, weight="bold")
            depths = [6,12] if row==2 else [2,6,12]
            ax.set_xticks(depths)
            pad = .07*(depths[-1]-depths[0])
            ax.set_xlim(depths[0]-pad,depths[-1]+pad)
            for method in methods:
                label, c, mark, line = style[method]
                p = data.loc[k].xs(method,level="mode").sort_index()
                assert list(p.index) == depths
                draw(ax,p,c,mark,line,alpha=.16 if screen else .21)
    handles = []
    for method in methods:
        label, c, mark, line = style[method]
        handles.append(Line2D([0],[0],label=label,color=c,lw=2.2,ls=line,
                              marker=mark,ms=6,mec="white",mew=.65))
    fig.legend(handles=handles,loc="upper center",frameon=False,ncol=len(methods),
               fontsize=8.7,handlelength=2.5,columnspacing=1.45,handletextpad=.45,
               labelcolor="linecolor",bbox_to_anchor=(.5,1.009))
    fig.text(.5, .009, "Number of hidden layers",ha="center",weight="bold",color=ink)
    fig.savefig(ROOT/"figures"/f"{file}.pdf")
    plt.close(fig)


if __name__=="__main__":
    learning()
    benchmark(screen=True)
    benchmark(screen=False)
