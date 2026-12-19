"""Generic visual defaults consumed by FigKit drawing mechanics."""

from __future__ import annotations

import matplotlib as mpl

from .palettes import COLORS

# Generic plot-helper defaults. Projects can adopt these or overlay selected values.
PLOT_STYLE = {
    "continuous_trace_lw": 1.6,
    "band_lw": 1.45,
    "reference_lw": 1.1,
    "band_alpha": 0.16,
    "reference_alpha": 0.65,
    "grid_color": COLORS["light_blue_gray"],
    "grid_lw": 0.55,
    "grid_alpha": 0.75,
    "tick_color": COLORS["blue_black"],
    "tick_pad": 2,
    "colorbar_outline_lw": 0.6,
    "colorbar_tick_width": 0.7,
    "colorbar_tick_length": 2.5,
}

# Reusable schematic roles. Values always come from the hue inventory above.
SCHEMATIC_COLORS = {
    "active": COLORS["warm_orange"],
    "passive": COLORS["light_gray"],
    "ink": COLORS["near_black"],
    "fill": COLORS["white"],
}

# Generic line weights and glyph sizes for schematic primitives.
SCHEMATIC_STYLE = {
    "title_size": 7.0,
    "box_text_size": 5.8,
    "legend_text_size": 5.8,
    "box_lw": 0.9,
    "arrow_lw": 0.9,
    "dash_lw": 0.8,
    "network_lw": 0.3,
    "node_lw": 0.5,
    "box_rounding": 0.11,
    "line_spacing": 1.05,
    "node_curve_bend": 0.16,
    "node_edge_inset": 0.90,
    "sublabel_size": 6.2,
    "box_title_size": 6.0,
    "axis_label_size": 5.2,
    "axis_lw": 0.7,
    "curve_lw": 1.1,
}

# Reusable fallback canvas width. Paper-specific source dimensions are supplied by a
# caller through figkit.config.load(..., canvas_defaults=...).
FIGURE_WIDTH = 183 / 25.4

PANEL_LABEL = {
    "fontsize": 10,
    "fontweight": "bold",
    "ha": "left",
    # The letter rises above its anchor, clear of titles and top ticks.
    "va": "bottom",
    "color": COLORS["black"],
}

LEGEND = {
    "loc": "upper right",
    "frameon": False,
    "handlelength": 1.8,
    "borderaxespad": 0.2,
    "labelspacing": 0.34,
}


DEFAULT_MPL_STYLE = {
    # Nature names Helvetica/Arial for figure text; Arial is used when present
    # and falls back to bundled DejaVu Sans for reproducibility.
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.titlesize": 7.0,
    "axes.labelsize": 6.8,
    "axes.linewidth": 0.7,
    "axes.edgecolor": COLORS["blue_black"],
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": 5.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 450,
}


def apply_matplotlib_style(*, overrides: "dict | None" = None) -> None:
    """Apply reusable defaults, optionally overlaid by an explicit caller style."""
    mpl.rcParams.update({**DEFAULT_MPL_STYLE, **(overrides or {})})
