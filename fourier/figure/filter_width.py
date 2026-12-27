"""Analytic check and illustration of one filter. No fitting or training."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]                 # the study, and the repository
from smoothness.networks import encode, filter_layer, LOG_F0, LOG_SPAN, WIDTH


def profile(f, f0, q):
    """Band-pass magnitude divided by peak magnitude, before output bias."""
    return 1 / np.sqrt(1 + (q * (f / f0 - f0 / f))**2)


def frequency(x):
    return encode(torch.as_tensor(x, dtype=torch.float64)).numpy()


def interval(x0, q):
    f0 = frequency(x0)
    def crossing(x):
        return profile(frequency(x), f0, q) - 1 / np.sqrt(2)
    return brentq(crossing, 0, x0), brentq(crossing, x0, 1)


def verify():
    # Compare the expression with actual project code for unequal corners
    # in both orders, including negative gains. This checks the continuous model.
    rng = np.random.default_rng(401)
    raw = torch.as_tensor(rng.uniform(-3, 3, (1, 128, 1, 3)))
    raw[0, 0, 0] = torch.tensor([.3, 0, 0])
    x = torch.linspace(0, 1, 1001, dtype=torch.float64)[:, None]
    orig = filter_layer(x, raw).numpy()
    p = torch.sigmoid(raw[0, :, 0] / WIDTH).numpy()
    low, high = (10**(LOG_F0 + LOG_SPAN*p[:, j]) for j in (1, 2))
    f0 = np.sqrt(low*high)
    q = f0/(low+high)
    assert np.max(q) == .5
    peak = (2*p[:, 0]-1)*low/(low+high)
    new = peak * profile(frequency(x), f0, q)
    print('Max absolute difference from filter_layer', np.max(np.abs(new-orig)))
    np.testing.assert_allclose(orig, new, atol=1e-13, rtol=1e-13)


def check_starts():
    """Reconstruct the 500-step final starts on the 60 smooth evaluation functions."""
    from smoothness.functions import Function
    from smoothness.models import model
    from smoothness.networks import start_seed
    from smoothness.protocol import STARTS
    from smoothness.run import MEMBERS
    net = model("phykan_5d_0_f4_gain30_bias")
    q = []
    for first, last in MEMBERS["measure"]:
        for i in range(first, last+1):
            target = Function(5, 4, i)
            for k in range(STARTS):
                w = net.start(start_seed("final", target, net, 1000+k))
                corners = w[:-1].double().reshape(-1, 3)[:, 1:]
                log_ratio = torch.sigmoid(corners / WIDTH).diff(dim=1) * LOG_SPAN * np.log(10)
                q.extend((0.5 / torch.cosh(log_ratio/2)).flatten().tolist())
    print("Number of initial filters", len(q), "min/median/max Q", np.quantile(q, [0,.5,1]))
    assert len(q) == 30000 and min(q) > .49997 and max(q) <= .5


def draw():
    plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'font.size': 10})
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    fig.subplots_adjust(left=.09, right=.65, bottom=.21, top=.8)
    x = np.linspace(0, 1, 1001)
    f0 = frequency(.5)
    print('Centre (Hz)', f0)
    ink, grey = '#18212B', '#526071'
    fig.text(.09,.895,'How narrow can one filter make a peak?',size=14,weight='bold',color=ink)
    ax.set(xlim=(0,1),ylim=(0,1.05),xlabel='Input',ylabel='Relative amplitude')
    ax.set_xticks([0,.25,.5,.75,1], ['0','0.25','0.5','0.75','1'])
    ax.set_yticks([0,.5,1/np.sqrt(2),1], ['0','0.5','0.707','1'])
    ax.tick_params(colors=grey,length=0,pad=5,labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', color='#DFE4E9', linewidth=.8)
    ax.axhline(1/np.sqrt(2),c=grey,lw=.9,ls=(0,(2,2)))
    p = fig.transFigure
    fig.text(.697,.792,'Filter',weight='bold',color=ink)
    fig.text(.96,.792,'Width',ha='right',weight='bold',color=ink)
    for j,(q,color,style) in enumerate([(.5,'#007979','-'),(1,'#74518A','--'),(2,'#AC5A20','-.')]):
        a,b=interval(.5,q)
        print('Q, lower, upper, width',q,a,b,b-a)
        ax.plot(x,profile(frequency(x),f0,q),color=color,lw=2.1,ls=style)
        ax.scatter([a,b],[1/np.sqrt(2)]*2,color=color,s=23,zorder=4)
        y=.704-j*.145
        fig.add_artist(plt.Line2D([.697,.737],[y,y],lw=2,ls=style,color=color,transform=p))
        fig.text(.748,y,f'Q = {q:g}',color=color,weight='bold',va='center')
        fig.text(.96,y,f'{b-a:.3f}',ha='right',color=ink,va='center')
        fig.text(.697,y-.067,'Current limit' if not j else 'Proposed biquad',color=grey,size=9)
    fig.text(.697,.19,'Width at half power',color=grey,size=9)
    fig.text(.697,.125,'Dots mark the two crossings',color=grey,size=9)
    for ext in ('png','pdf'):
        fig.savefig(HERE/'outputs'/f'filter_width.{ext}',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    torch.set_num_threads(1)
    verify()
    check_starts()
    draw()
