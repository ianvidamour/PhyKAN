"""Shared plot helpers reused by more than one figure.

Defined once so every figure draws bands, styles log axes, aggregates runs, and
draws panel letters the same way. Panels are sized by the layout grid; drawing
helpers do not resize their axes.

Contents:
- ``draw_band``       — centre line with a shaded uncertainty band.
- ``style_log_axes``  — quiet log-x quantitative-panel styling.
- ``median_band``     — per-size run aggregation to (median, q25, q75); the paper's band.
- ``mean_band`` / ``gmean_band`` — arithmetic / geometric alternatives, same signature.
- ``exp_average``     — the RL scripts' exponential trial-length smoothing.
- ``panel_label``     — one house-style panel letter at figure coordinates.
- ``pair_title``      — one title centred above a left/right axes pair.
"""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from scipy import stats

from .style import PANEL_LABEL, PLOT_STYLE


# ── drawing ──────────────────────────────────────────────────────────────────
def draw_band(ax: Axes, x, centre, lower, upper, *, color, label, marker="o",
              visual: "dict | None" = None) -> None:
    """Central-tendency line with a shaded [lower, upper] band, sorted by x."""
    order = np.argsort(np.asarray(x, float))
    x = np.asarray(x, float)[order]
    visual = visual or {}
    ax.fill_between(x, np.asarray(lower, float)[order], np.asarray(upper, float)[order],
                    color=color, alpha=visual.get("band_alpha", PLOT_STYLE["band_alpha"]),
                    linewidth=0, zorder=1)
    ax.plot(x, np.asarray(centre, float)[order], color=color, marker=marker, markersize=4.2,
            markeredgewidth=0.9, linewidth=visual.get("band_lw", PLOT_STYLE["band_lw"]),
            label=label, zorder=3)


def style_log_axes(ax: Axes, *, xlabel: str = "Trainable parameters",
                   ylabel: str = "", title: str | None = None, log_y: bool = False,
                   visual: "dict | None" = None) -> None:
    """Log-x quantitative panel: y-grid, hidden top/right spines, quiet ticks.

    ``log_y=True`` also sets the y-axis to log scale (log-log panel); the caller must
    then set an explicit, strictly-positive lower ``ylim`` (0 is invalid on a log axis).
    """
    ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if title:
        ax.set_title(title, pad=4, weight="semibold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    visual = visual or {}
    ax.grid(True, which="major", axis="y",
            color=visual.get("grid_color", PLOT_STYLE["grid_color"]),
            linewidth=visual.get("grid_lw", PLOT_STYLE["grid_lw"]),
            alpha=visual.get("grid_alpha", PLOT_STYLE["grid_alpha"]))
    ax.grid(False, which="minor")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=visual.get("tick_color", PLOT_STYLE["tick_color"]),
                   pad=visual.get("tick_pad", PLOT_STYLE["tick_pad"]))


def attach_colorbar(cax: Axes, mappable, *, label: str | None = None,
                    outline_lw: float | None = None, visual: "dict | None" = None):
    """Draw a house-styled colorbar into a dedicated grid cell ``cax``.

    The colorbar has its OWN grid cell: declare its width and the gap before it as
    columns in the layout, so the geometry stays grid-driven (never a post-hoc steal
    of space). Matching the bar's height to a heatmap is the LAYOUT's job, not this
    helper's: give an equal-aspect (square) heatmap a square cell and the colorbar a
    cell of that same height (see figure_feynman), and the bar fills its cell and
    equals the image by construction. ``mappable`` is the image/pcolormesh to map.
    """
    visual = visual or {}
    fig = cax.figure
    cb = fig.colorbar(mappable, cax=cax)
    cb.outline.set_linewidth(
        visual.get("colorbar_outline_lw", PLOT_STYLE["colorbar_outline_lw"])
        if outline_lw is None else outline_lw
    )
    cax.tick_params(colors=visual.get("tick_color", PLOT_STYLE["tick_color"]),
                    width=visual.get("colorbar_tick_width", PLOT_STYLE["colorbar_tick_width"]),
                    length=visual.get("colorbar_tick_length", PLOT_STYLE["colorbar_tick_length"]))
    if label:
        cb.set_label(label)
    return cb


# ── layout ───────────────────────────────────────────────────────────────────
def pair_title(fig, ax_left: Axes, ax_right: Axes, text, *,
               pad: float = 4.0, weight: str = "semibold",
               fontsize: float | None = None) -> None:
    """One title centred above a left/right axes pair.

    Two adjacent panels showing one worked example (a full trace beside its zoom,
    a trajectory beside its derived curve) should carry ONE title, not the same
    text repeated via ``Axes.set_title`` on each half. ``pad`` matches the points
    convention ``Axes.set_title(pad=...)`` uses. Positions are read with
    ``original=True`` after ``fig.canvas.draw()``, like ``place_panel_letters``,
    so an aspect-locked or twinned axes still measures correctly.

    ``text`` is a string, or a sequence of ``(part, colour)`` segments when the title
    names a series whose colour carries meaning — an "(Exp)" tag in the experimental
    colour, say. Segments pack on one baseline with their own spacing (put the space in
    the part that owns it), and the assembled title is centred exactly where the plain
    string would be. ``colour=None`` leaves a segment in the default text colour.
    """
    fig.canvas.draw()
    W, H = fig.get_size_inches()
    pos_left = ax_left.get_position(original=True)
    pos_right = ax_right.get_position(original=True)
    x = (pos_left.x0 + pos_right.x1) / 2
    y = max(pos_left.y1, pos_right.y1) + (pad / 72.0) / H
    size = fontsize if fontsize is not None else mpl.rcParams["axes.titlesize"]
    if isinstance(text, str):
        fig.text(x, y, text, ha="center", va="bottom", weight=weight, fontsize=size)
        return
    parts = [TextArea(part, textprops={"weight": weight, "fontsize": size,
                                       **({} if colour is None else {"color": colour})})
             for part, colour in text]
    fig.add_artist(AnnotationBbox(
        HPacker(children=parts, align="baseline", pad=0, sep=0),
        (x, y), xycoords="figure fraction", box_alignment=(0.5, 0.0),
        frameon=False, pad=0))


def panel_label(fig, label, x, y, *, label_style: "dict | None" = None, **overrides) -> None:
    """Draw a panel letter (a, b, c, …) at figure coords (x, y) in the house style.

    One shared helper so every figure draws its panel letters identically. The shared
    default (PANEL_LABEL in style.py) uses va="bottom" — the letter rises ABOVE the
    anchor y, clear of the title and top tick. A figure whose layout needs the letter to
    hang from the top passes ``va="top"`` (and should say why at the call site).
    """
    fig.text(x, y, label, **{**PANEL_LABEL, **(label_style or {}), **overrides})


# ── aggregation ──────────────────────────────────────────────────────────────
# `median_band` is the paper's one spread convention, used on every quantitative panel
# (audits/band_statistics.md). `mean_band` and `gmean_band` are general alternatives with the
# same signature; their own conventions are deliberate — the arithmetic band uses the
# POPULATION std (numpy's ddof=0 default) and the geometric band the SAMPLE gstd (scipy's
# ddof=1 default).
def mean_band(values) -> "tuple[float, float, float]":
    """Arithmetic (mean, mean-std, mean+std) over a size's run values (ddof=0)."""
    v = np.asarray(values, float)
    m, s = float(v.mean()), float(v.std())
    return m, m - s, m + s


def gmean_band(values) -> "tuple[float, float, float]":
    """Geometric (gmean, gmean/gstd, gmean*gstd) — for log-distributed metrics
    such as MSE (gstd ddof=1). Multiplicative spread, no band for one sample."""
    v = np.asarray(values, float)
    g = float(stats.gmean(v))
    gs = float(stats.gstd(v)) if v.size > 1 else 1.0
    return g, g / gs, g * gs


def median_band(values) -> "tuple[float, float, float]":
    """Robust (median, 25th percentile, 75th percentile) over a size's run values.

    The paper's band, on every quantitative panel (audits/band_statistics.md). A run that
    fails to train shifts the median barely at all and cannot move a quartile unless such
    runs exceed a quarter of the sample, so the band describes the runs that trained rather
    than being dominated by the ones that did not. Needs no distributional assumption, which
    is what makes ONE convention serve both the linear panels and the log-scale MSE panels:
    percentiles are invariant under the log transform, where gmean +/- gstd assumes
    lognormality. A single sample gives a zero-width band, as does any sample whose middle
    half is constant -- both are the honest reading, not a missing band.
    """
    v = np.asarray(values, float)
    return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))


def exp_average(signal, tau: float = 10.0, dt: float = 1.0) -> np.ndarray:
    """Exponentially-smoothed copy of a 1-D signal: y[i] = (1-a)·y[i-1] + a·x[i], a = dt/tau.

    The RL scripts' trial-length smoothing, verbatim (y[0] = 0 as in the originals);
    its peak is the per-run "best upright duration" the CartPole panels reduce to.
    Defined once here — previously duplicated by the cartpole and memkan builds."""
    out = np.zeros_like(signal, dtype=float)
    alpha = dt / tau
    for i in range(1, len(signal)):
        out[i] = (1 - alpha) * out[i - 1] + alpha * signal[i]
    return out
