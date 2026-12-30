"""One design for all the figures of this study, on top of FigKit, in the look of the PhyKAN paper (arXiv 2606.23742).

FigKit gives the standard panels, the type and the line weights. This file holds only what belongs to our figures: the width of
the y-axis labels, from which the whole grid is solved, and the colour of each network.
"""
from figkit import config, layout, legos
from figkit.palettes import COLORS
from figkit.style import PANEL_LABEL, PLOT_STYLE
from matplotlib.colors import to_rgb

CANVAS = {'width_in': legos.NATURE_DOUBLE_COLUMN, 'height': 'auto'}
LABEL_STACK_IN = 0.441          # the paper's value, so that a panel here has exactly the size of a panel there
GRID, SHAPES = legos.two_column_set(CANVAS['width_in'], LABEL_STACK_IN)
# The plots: a whole row of four exactly square cells (figkit's free row), the same in every row, so columns line up. The gap is the
# one figkit's pair of panels uses for the second panel's own tick numbers.
SQUARE_IN = (GRID['row_span_in'] - 3 * legos.TWO_FIGURES_GAP_IN) / 4
layout.register_shape('four_squares', layout.free_row_shape(GRID['row_span_in'], (1, 1, 1, 1), legos.TWO_FIGURES_GAP_IN, SQUARE_IN,
                                                            letters=4))
SHAPES = layout.registered_shapes()
ROW_BELOW_IN, ROW_ABOVE_IN = 0.36, 0.25        # room for the x-axis labels below a row, and for a title and letter above it
ROWS = layout.solve_row_grid(ROW_BELOW_IN, ROW_ABOVE_IN)

LAYOUT = {'rows': 1, 'cols': 2, 'panel_aspect': 1.33, 'col_ratios': None, 'row_ratios': None, 'row_heights_in': None,
          **{knob: GRID[knob] for knob in ('margin_left_in', 'margin_right_in', 'wspace_in')},
          **{knob: ROWS[knob] for knob in ('margin_top_in', 'margin_bottom_in', 'hspace_in')}}

# One colour for one family, everywhere. Teal is PhyKAN and dark slate its rival, as in the paper. Orange means hardware there, and
# nothing here ran on hardware, so it is not used. An open marker is a variant of the network with the same colour.
TEAL, SLATE, TAUPE, GREY = COLORS['teal'], COLORS['dark_slate'], COLORS['soft_taupe'], COLORS['light_gray']
MUTED = COLORS['muted_blue_gray']
PLUM = COLORS['ink_plum']                      # the functions to learn, which belong to no network
IVORY = COLORS['warm_ivory']


def load_config(folder):
    return config.load(folder, canvas_defaults=CANVAS, layout_defaults=LAYOUT)


def check(fig, rows=ROWS):
    """The kit's proofs: labels fit in their gutters, rows sit on the shared grid, and the page is a legal journal size.
    rows: the margins above and below the rows, for a figure whose figure.toml declares its own."""
    layout.check_label_gutters(fig)
    layout.check_row_spans(fig, margin_left_in=GRID['margin_left_in'], margin_right_in=GRID['margin_right_in'])
    layout.check_row_gutters(fig, **{knob: rows[knob] for knob in ('margin_top_in', 'margin_bottom_in', 'hspace_in')})
    layout.check_nature_dimensions(fig)


def pale(color, white):
    """The colour mixed with white. white: 0 leaves it as it is, 1 gives white."""
    return tuple(white + (1 - white) * part for part in to_rgb(color))


def tidy(ax):
    """The look of every plot: light horizontal lines, no frame above and on the right."""
    ax.grid(True, axis='y', color=PLOT_STYLE['grid_color'], lw=PLOT_STYLE['grid_lw'], alpha=PLOT_STYLE['grid_alpha'])
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(colors=PLOT_STYLE['tick_color'], pad=PLOT_STYLE['tick_pad'])


# ---- Sizes. Everything comes from figkit; these name the few marks figkit has no entry for, in figkit's own numbers. -------------------
MARKER = dict(markersize=4.2, markeredgewidth=0.9)       # the markers of figkit.plotting.draw_band, for marks drawn without it
KEPT = dict(lw=PLOT_STYLE['band_lw'] / 2, markersize=MARKER['markersize'] * 0.65, markeredgewidth=MARKER['markeredgewidth'] / 2)
#                                                         a kept network that is not the winner: half the winner's line
REFERENCE = dict(color=MUTED, lw=PLOT_STYLE['reference_lw'], alpha=PLOT_STYLE['reference_alpha'], ls=(0, (2, 2)))
#                                                         the dashed line: the end of the tested budgets
STAR_SIZE = PANEL_LABEL['fontsize']                       # the star that marks a significant winner, as large as a panel letter
CAP_SIZE = 2                                              # the caps of the error bars, in points
