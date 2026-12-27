"""Draw the two H3 target shapes. No model predictions or training data."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def peak(x, skew):
    """A quartic hill with maximum 1 at x=0.5 and minimum 0 on [0, 1].

    For t = 2x - 1, the derivative with respect to t is proportional to
    -t (1+t) (1-(1-skew)t). The left end is horizontal. The right end
    is horizontal at skew=0 and has zero curvature at skew=2/5.
    Reflect with peak(1-x, skew) to exchange the two sides.
    """
    t = 2*x - 1
    drop = t**2/2 + skew*t**3/3 - (1-skew)*t**4/4
    return 1 - drop/(1/2 + skew/3 - (1-skew)/4)


def draw():
    plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.15))
    fig.subplots_adjust(left=.078, right=.98, bottom=.24, top=.74, wspace=.20)
    x = np.linspace(0, 1, 801)
    ink, grey, plum = '#18212B', '#526071', '#54495E'
    configs = [
        (0, 'H3a   Both sides level off', 'PhyKAN', '#007979'),
        (.4, 'H3b   One side keeps falling', 'SiLU', '#795939'),
    ]
    for ax, (skew, title, unit, color) in zip(axes, configs):
        y = peak(x, skew)
        assert x[y.argmax()] == .5 and y.max() == 1 and abs(y.min()) < 1e-12
        ax.set_title(title, loc='left', fontsize=13, fontweight='bold', color=ink, pad=30)
        ax.text(0, 1.083, 'Predicted advantage for ' + unit, transform=ax.transAxes,
                fontsize=10.5, color=color, fontweight='medium')
        ax.set(xlim=(-.025, 1.025), ylim=(-.07, 1.06))
        ax.set_xticks([0, .5, 1], ['0', '0.5', '1'])
        ax.set_yticks([0, .5, 1], ['0', '0.5', '1'])
        ax.tick_params(colors=grey, length=0, pad=5, labelsize=9)
        ax.set_xlabel('Input', color=ink, labelpad=4)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color='#DFE4E9', linewidth=.8)
        ax.axvline(.5, color='#CCD3D9', ls=(0, (3, 3)), lw=.9)
        ax.plot(x, y, color=plum, lw=2.5, solid_capstyle='round')
        for part in [x < .11, x > .89]:
            ax.plot(x[part], y[part], color=color, lw=3.4, solid_capstyle='round')
        ax.scatter([0, 1], [y[0], y[-1]], s=27, color=color, zorder=4)
    axes[0].set_ylabel('Target value', color=ink, labelpad=6)
    out = Path(__file__).resolve().parent / 'outputs'
    for suffix in ['png', 'pdf']:
        fig.savefig(out / ('peak_shapes.' + suffix), dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw()
