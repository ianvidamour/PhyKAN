"""Plot the node's activity and its derivative on the same input interval."""
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # the repository, for common/
from common.constants import RHO as rho, S as s, T      # noqa: E402  the rule's constants

x_low = (1 - np.sqrt(1 - rho)) / 2
x_high = (1 + np.sqrt(1 - rho)) / 2


def sigmoid(z):
    return 1 / (1 + np.exp(-z / s))


def slope(z):
    x = sigmoid(z)
    return x * (1 - x) / s


if __name__ == "__main__":
    np.testing.assert_allclose(sigmoid(np.array([-T, T])), [x_low, x_high])
    np.testing.assert_allclose(slope(np.array([-T, T])), rho * slope(0))
    mpl.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans",
                         "font.size":8.6, "axes.spines.right":False, "axes.spines.top":False,
                         "axes.spines.left":False, "axes.spines.bottom":False})
    z = np.linspace(-2.2, 2.2, 1201)
    ink, green, rust = "#152E44", "#00674F", "#AC4006"
    fig, (left, right) = plt.subplots(1,2, figsize=(7.14,2.05))
    fig.subplots_adjust(left=.087,right=.983,bottom=.257,top=.79,wspace=.304)
    for ax, curve, title in [(left,sigmoid,r"Node activity   $\sigma(z_j)$"),
                             (right,slope,r"Slope of the activity curve   $\sigma^\prime(z_j)$")]:
        ax.set_xlim(-2.2, 2.2)
        ax.set_title(title, color=ink, fontweight="bold", fontsize=9.6, loc="left", pad=8)
        ax.axvspan(-T,T,color="#D6F2E7",lw=0)
        ax.axhline(0,color="#8394A2",lw=1)
        ax.plot(z, curve(z), lw=2.3, color=ink)
        for t in [-T,T]:
            ax.axvline(t,ls=(0,(3,2)),lw=1.1,c=green)
            ax.scatter(t,curve(t),s=35,zorder=5,edgecolor="white",lw=.9,c=rust)
        ax.set_xticks([-2,-T,0,T,2],["−2","−0.881","0","0.881","2"])
        ax.set_xlabel(r"Filter sum $z_j$",labelpad=1.7,color=ink)
        ax.tick_params(length=0, pad=3,labelsize=8.6,colors=ink)
        for label in ax.get_xticklabels()[1::2]:
            label.set_color(green)
            label.set_weight("bold")
    left.set_ylim(0,1.035)
    left.set_yticks([0,x_low,.5,x_high,1],["0","0.146","0.5","0.854","1"])
    for t in [-T,T]:
        left.hlines(sigmoid(t),-2.2,t,lw=1.1,color=rust,ls="--")
    right.set_ylim(0,.535)
    right.set_yticks([0,.25,.5],["0","0.25","0.50"])
    right.axhline(.25,lw=1.1,color=rust,ls="--")
    right.text(0,.18,"Half the peak slope",ha="center",color=rust,fontsize=8)
    fig.savefig(Path(__file__).resolve().parent / "figures" / "node.pdf")
