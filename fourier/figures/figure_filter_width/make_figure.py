"""Analytic check and illustration of one filter. No fitting or training."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
# the study's design, the study, the repository, and figkit
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]), str(HERE.parents[2]), str(HERE.parents[2] / "common/figkit")]
from figkit import layout, legos, schematic, style
from matplotlib.lines import Line2D

import phykan_design as design
from smoothness.networks import encode, filter_layer, LOG_F0, LOG_SPAN, WIDTH

CONFIG = design.load_config(HERE)
HALF_POWER = 1 / np.sqrt(2)
# Q: line and name. All three are filters of a PhyKAN, so all are teal; the sharper the filter, the paler its line.
FILTERS = {0.5: dict(color=design.TEAL, ls="-", name="Current limit"),
           1: dict(color=design.pale(design.TEAL, 0.25), ls="--", name="Proposed biquad"),
           2: dict(color=design.pale(design.TEAL, 0.45), ls="-.", name="Proposed biquad")}


def profile(f, f0, q):
    """Band-pass magnitude divided by peak magnitude, before output bias."""
    return 1 / np.sqrt(1 + (q * (f / f0 - f0 / f))**2)


def frequency(x):
    return encode(torch.as_tensor(x, dtype=torch.float64)).numpy()


def interval(x0, q):
    f0 = frequency(x0)
    def crossing(x):
        return profile(frequency(x), f0, q) - HALF_POWER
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
    print("Max absolute difference from filter_layer", np.max(np.abs(new-orig)))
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


def curves(ax):
    x = np.linspace(0, 1, 1001)
    centre = frequency(0.5)
    print("Centre (Hz)", centre)
    ax.axhline(HALF_POWER, **design.REFERENCE)
    for q, look in FILTERS.items():
        left, right = interval(0.5, q)
        print("Q, lower, upper, width", q, left, right, right - left)
        ax.plot(x, profile(frequency(x), centre, q), color=look["color"], ls=look["ls"],
                lw=style.PLOT_STYLE["continuous_trace_lw"])
        ax.plot([left, right], [HALF_POWER, HALF_POWER], ls="", marker="o", color=look["color"], **design.MARKER,
                zorder=4)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Input", ylabel="Relative amplitude")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.5, HALF_POWER, 1], ["0", "0.5", "0.707", "1"])
    ax.set_title("How narrow can one filter make a peak?", loc="left", pad=4, weight="semibold")
    design.tidy(ax)


def widths(ax):
    """The key of the curves, with the width of each."""
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    size = style.DEFAULT_MPL_STYLE["font.size"]
    small = style.SCHEMATIC_STYLE["legend_text_size"]
    schematic.text(ax, 0, 0.95, "Filter", size, weight="bold", ha="left")
    schematic.text(ax, 0.75, 0.95, "Width", size, weight="bold", ha="right")
    for y, (q, look) in zip((0.79, 0.58, 0.37), FILTERS.items()):
        left, right = interval(0.5, q)
        ax.add_line(Line2D([0, 0.13], [y, y], color=look["color"], ls=look["ls"],
                           lw=style.PLOT_STYLE["continuous_trace_lw"]))
        schematic.text(ax, 0.17, y, f"Q = {q:g}", size, weight="bold", color=design.TEAL, ha="left")
        schematic.text(ax, 0.17, y - 0.08, look["name"], small, color=design.MUTED, ha="left")
        schematic.text(ax, 0.75, y, f"{right - left:.3f}", size, ha="right")
    schematic.text(ax, 0, 0.13, "Width at half power", small, color=design.MUTED, ha="left")
    schematic.text(ax, 0, 0.05, "Dots mark the two crossings", small, color=design.MUTED, ha="left")


def draw():
    style.apply_matplotlib_style()
    lay = dict(CONFIG["layout"], row_heights_in=[legos.LANDSCAPE_H_IN],
               row_heights_in_reason="one landscape panel of the kit")
    fig = layout.new_figure({**CONFIG, "layout": lay})
    cells = layout.grid(fig, lay)
    curves(fig.add_subplot(cells[0, 0]))
    widths(fig.add_subplot(cells[0, 1]))
    design.check(fig)
    for ending in ("png", "pdf"):
        fig.savefig(HERE / "outputs" / f"filter_width.{ending}", facecolor="white")


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
    check_starts()
    draw()
