"""The shared lego catalog: the standard brick set, and the journal sizes it is cut for.

``figkit.layout`` is the MECHANISM -- what a shape is, how the grid is solved, how the
result is proved. This module is the DEFAULTS: the actual brick sizes a figure set is built
from. Both belong in figkit rather than in one paper's design file, by the same reasoning
that puts ``style.DEFAULT_MPL_STYLE`` and ``palettes`` here: a second manuscript wants the
same bricks, and copying a catalog per paper is redundancy, not customisation.

The line between the two layers:

    A number lives HERE if the next paper would want the same one.
    A number lives in the PAPER'S design file if it was measured from that paper's content.

Only one geometry number fails that test, and it is the one the whole grid solves from:
``label_stack_in``, the widest y-axis decoration the paper's own tick labels and font
actually occupy. Everything else -- margins, the column gap, the one column width -- follows
from it (``layout.solve_column_grid``).

A paper builds its set in one call::

    COLUMN_GRID, SHAPES = legos.two_column_set(legos.NATURE_DOUBLE_COLUMN, LABEL_STACK_IN)

and then registers any brick of its own ON TOP, with ``layout.register_shape``. ``SHAPES``
is the live catalog, so those appear there too. A paper never edits this file to size its
own figures; it edits it only to add a brick the NEXT paper should also get -- which is the
last step of the promotion path:

    used once      -> built inline in the figure
    used twice     -> registered in the paper's design file
    wanted by two papers -> moved here
"""

from __future__ import annotations

from typing import Any

from figkit import layout
from figkit.layout import PanelShape

# ── Journal canvas widths ─────────────────────────────────────────────────────────────
# Nature's two standard figure widths; the depth limit is layout.NATURE_MAX_DEPTH_MM.
NATURE_DOUBLE_COLUMN = 183 / 25.4
NATURE_SINGLE_COLUMN = 89 / 25.4

# ── The standard brick set ────────────────────────────────────────────────────────────
# Fixed heights per brick type, in inches. These are house style, not derived: a panel
# type's height is part of what it is, so re-solving the column width moves no figure's
# height, and a figure's total height is just its stacked rows.
LANDSCAPE_H_IN = 1.6031          # one result panel
PAIR_H_IN = 1.1550               # either kind of split block, so one can replace the other

# Each block's INNER gap. A block's inner gap is its own business and matches nothing else;
# only the outer width has to agree, which is what keeps the two interchangeable.
DOUBLE_FIGURE_GAP_IN = 0.158     # the halves' inner edges are quiet: ticks, no numbers
TWO_FIGURES_GAP_IN = 0.351       # holds the second figure's own y tick numbers


def two_column_set(canvas_w_in: float, label_stack_in: float, *,
                   landscape_h_in: float = LANDSCAPE_H_IN,
                   pair_h_in: float = PAIR_H_IN,
                   double_figure_gap_in: float = DOUBLE_FIGURE_GAP_IN,
                   two_figures_gap_in: float = TWO_FIGURES_GAP_IN,
                   ) -> "tuple[dict[str, Any], dict[str, PanelShape]]":
    """Solve a two-column grid from the label stack and register the standard bricks at it.

    Returns ``(grid, shapes)``: the solved layout knobs from ``layout.solve_column_grid``,
    and the live catalog. Every brick here is ONE column wide -- half the figure, minus the
    label gutters it shares -- which is what makes them interchangeable and fixes the panel
    letters' x-positions. A brick with a width of its own is exactly what breaks alignment.

    The heights are keyword arguments so a paper with a different house style overrides one
    number rather than restating the catalog.
    """
    grid = layout.solve_column_grid(canvas_w_in, label_stack_in)
    column = grid["column_width_in"]
    layout.register_shape("landscape", layout.landscape_shape(column, landscape_h_in))
    # two halves under ONE letter, a y-axis on each OUTER edge -- the widest-gutter case,
    # and therefore the brick that sets the paper's margins
    layout.register_shape("double_figure", layout.pair_shape(
        column, pair_h_in, double_figure_gap_in, labels_right=True, letters=1))
    # two separately-lettered figures, one y-axis each
    layout.register_shape("two_figures", layout.pair_shape(
        column, pair_h_in, two_figures_gap_in, labels_right=False, letters=2))
    return grid, layout.registered_shapes()


# ── Asking a brick for its size ───────────────────────────────────────────────────────
def lego_cell_in(lego: str) -> "tuple[float, float]":
    """One brick's outer cell size in inches (a split block's cells plus its inner gaps)."""
    s = layout.get_shape(lego)
    if s.width_in is None or s.height_in is None:
        raise ValueError(f"lego_cell_in: {lego!r} has a free dimension "
                         f"(width={s.width_in}, height={s.height_in}); its size comes from "
                         f"the cell it is given, not from the catalog")
    if s.cell_ratios is not None:          # a free row's width_in is already the whole span
        return s.width_in, s.height_in
    if s.pair_gap_in is not None:          # a pair's width_in is EACH half
        return 2 * s.width_in + s.pair_gap_in, s.height_in
    return s.width_in, s.height_in


def art_frame(lego: str, frame_w: float) -> "tuple[float, float]":
    """The coordinate frame a schematic's art should be composed in, DERIVED from the cell
    it fills -- so it can never letterbox and never needs re-deriving by hand.

    A schematic panel should ASK for its frame rather than declare one and be policed by an
    assertion in ``make_figure.py``: that inversion is why panel art had to be re-typed every
    time a cell changed. ``frame_w`` is the art's own x-unit scale (every element's centre is
    expressed in it); the height follows from the brick's aspect.
    """
    w_in, h_in = lego_cell_in(lego)
    return frame_w, frame_w * h_in / w_in
