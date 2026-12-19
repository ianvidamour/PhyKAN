"""Figure creation and grid layout with auto-height.

The panel's overall size comes from the grid, uniformly across figures. Geometry is
authored in inches (canvas width, margins, inter-panel gaps) and converted to the
Matplotlib fractions internally, so a figure declares physical intent and the height
follows from the layout unless it is explicitly fixed. See specs/CODE_SPECIFICATION.md.

Public API:
- ``new_figure(cfg)``                 -> a Figure sized from cfg["canvas"]/["layout"]
- ``grid(fig, layout, **overrides)``  -> a GridSpec with margins/gaps from the layout
- ``subgrid(fig, cell, rows, cols)``  -> a nested grid inside one outer-grid cell (inch gaps)
- ``PanelShape`` -> one lego: a FIXED width and a FIXED height, identical everywhere that
  panel type appears (height is never derived from width). ``row_height_in(shapes)``,
  ``shape_row(fig, cell, shapes)`` build a row from them
- ``solve_column_grid()``  -> the margins, column gap and single column width solved
  TOGETHER from what a y-axis label actually needs, so every shape shares one grid
- ``landscape_shape()``, ``pair_shape()``, ``square_pair()`` -> recipes for common shapes,
  parameterised by your own numbers; ``register_shape()``/``get_shape()`` -> a
  project-level catalog of the shapes built from them
- ``measure_axis_stacks(ax)`` -> how far a y-axis's decorations reach outside the frame
  (tick labels + ylabel only -- never ``get_tightbbox``, which also counts artwork)
- ``check_label_gutters(fig)``, ``check_nature_dimensions(fig)`` -> build-time proofs that
  no label collides or leaves the page, and that the canvas is a legal journal size
- ``place_panel_letters(fig, axes)``  -> house-style letters at each panel's top-left
- ``adjust_frame(ax, ...)``           -> reasoned post-draw frame exception
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec, SubplotSpec

from .plotting import panel_label

MM_PER_IN = 25.4


def _geometry(canvas: Mapping[str, Any], layout: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve per-cell and canvas sizes (inches) from the canvas/layout declarations.

    Column widths and row heights follow the ``col_ratios``/``row_ratios`` knobs
    (uniform ``[1, 1, ...]`` by default). ``panel_aspect`` ties the reference (mean)
    column width to the reference row height, so auto-height still follows from width.
    """
    W = float(canvas["width_in"])
    rows, cols = int(layout["rows"]), int(layout["cols"])
    L, R = layout["margin_left_in"], layout["margin_right_in"]
    T, B = layout["margin_top_in"], layout["margin_bottom_in"]
    wsp, hsp = layout["wspace_in"], layout["hspace_in"]
    aspect = layout["panel_aspect"]
    cr = list(layout.get("col_ratios") or [1.0] * cols)
    rr = list(layout.get("row_ratios") or [1.0] * rows)

    usable_w = W - L - R - (cols - 1) * wsp
    ref_w = usable_w / cols                     # mean column width (aspect reference)
    ref_h = ref_w / aspect                      # mean row height
    col_w = [usable_w * c / sum(cr) for c in cr]

    # Row heights. Two paths:
    #  - row_heights_in given (opt-in): rows are AUTHORED in inches, the canvas height is
    #    derived to honour them exactly, and the inter-row gap is converted against the true
    #    mean row height (sum/rows). This is the correct, physical path.
    #  - otherwise (default, unchanged): rows scale from panel_aspect via ref_h, and the gap
    #    is converted against ref_h. Kept identical so existing figures do not move.
    row_heights_in = layout.get("row_heights_in")
    if row_heights_in:
        rh = [float(x) for x in row_heights_in]
        rr = rh                                          # height_ratios (proportional)
        row_h = rh                                       # actual physical row heights
        hspace_ref = sum(rh) / rows                      # matplotlib gap = hspace_frac * mean cell
        H = T + B + sum(rh) + (rows - 1) * hsp
    else:
        row_h = [ref_h * r / (sum(rr) / rows) for r in rr]
        hspace_ref = ref_h
        H = T + B + sum(row_h) + (rows - 1) * hsp if canvas["height"] == "auto" else float(canvas["height"])
    return {"W": W, "H": H, "L": L, "R": R, "T": T, "B": B,
            "rows": rows, "cols": cols, "ref_w": ref_w, "ref_h": ref_h,
            "hspace_ref": hspace_ref,
            "col_w": col_w, "row_h": row_h, "col_ratios": cr, "row_ratios": rr,
            "wsp": wsp, "hsp": hsp}


def new_figure(cfg: Mapping[str, Any]) -> Figure:
    """Create the figure at the width from cfg, with height auto-computed (or fixed).

    Reports the final physical size at build time, so the actual width and
    auto-derived height are visible.
    """
    g = _geometry(cfg["canvas"], cfg["layout"])
    fig = plt.figure(figsize=(g["W"], g["H"]))
    print(f"figure canvas: {g['W']:.3f} x {g['H']:.3f} in "
          f"({g['W'] * MM_PER_IN:.1f} x {g['H'] * MM_PER_IN:.1f} mm)")
    return fig


def grid(fig: Figure, layout: Mapping[str, Any], *, reason: str | None = None,
         **overrides: Any) -> GridSpec:
    """Build a GridSpec from a layout dict, converting inch margins/gaps to fractions.

    ``**overrides`` (e.g. ``wspace_in=0.9``) win over the layout for this figure. An
    override is a departure from the manifest's declared geometry, so it must carry a
    ``reason=`` at the call site — the same rule ``config.load`` enforces on a knob that
    departs from its default, and ``subgrid`` on a non-uniform split. A plain
    ``grid(fig, layout)`` needs no reason.
    """
    if overrides and not reason:
        knobs = ", ".join(sorted(overrides))
        raise ValueError(
            f"layout.grid: overriding {knobs} departs from the manifest layout; add "
            f"reason='...' saying why this figure needs a value its figure.toml does not "
            f"declare (or move the value into figure.toml with its _reason).")
    lay = {**layout, **overrides}
    W, H = fig.get_size_inches()
    g = _geometry({"width_in": W, "height": H}, lay)
    return fig.add_gridspec(
        g["rows"], g["cols"],
        left=g["L"] / W, right=1 - g["R"] / W,
        top=1 - g["T"] / H, bottom=g["B"] / H,
        width_ratios=g["col_ratios"], height_ratios=g["row_ratios"],
        wspace=(g["wsp"] / g["ref_w"]) if g["cols"] > 1 else 0.0,
        hspace=(g["hsp"] / g["hspace_ref"]) if g["rows"] > 1 else 0.0,
    )


def subgrid(fig: Figure, parent: SubplotSpec, rows: int, cols: int, *,
            col_ratios: "list[float] | None" = None, row_ratios: "list[float] | None" = None,
            wspace_in: float = 0.0, hspace_in: float = 0.0,
            reason: str | None = None) -> GridSpecFromSubplotSpec:
    """Split one cell of an outer grid into a nested grid, inch gaps like ``grid``.

    ``parent`` is a cell (or cell range) of an outer grid, e.g. ``outer[0]`` or
    ``outer[1:]``. Gaps are given in inches and converted to fractions using the parent
    cell's own physical size, so a nested grid reads the same as the top-level ``grid``.

    A non-uniform split or a non-zero nested gap is authored local geometry and must
    carry a ``reason=`` at the call site. A gap-free uniform split needs no reason.
    """
    cr = [float(x) for x in (col_ratios or [1.0] * cols)]
    rr = [float(x) for x in (row_ratios or [1.0] * rows)]
    authored_exception = (
        cr != [1.0] * cols or rr != [1.0] * rows
        or wspace_in != 0.0 or hspace_in != 0.0
    )
    if authored_exception and not reason:
        raise ValueError(
            "layout.subgrid: a non-uniform split or non-zero nested gap needs "
            "reason='...' saying why this local geometry departs from a gap-free "
            "uniform split.")
    W, H = fig.get_size_inches()
    box = parent.get_position(fig)
    cell_w, cell_h = box.width * W, box.height * H         # parent cell size, inches
    mean_w = (cell_w - (cols - 1) * wspace_in) / cols      # mean sub-axis width (gap ref)
    mean_h = (cell_h - (rows - 1) * hspace_in) / rows
    return parent.subgridspec(
        rows, cols,
        width_ratios=cr, height_ratios=rr,
        wspace=(wspace_in / mean_w) if cols > 1 else 0.0,
        hspace=(hspace_in / mean_h) if rows > 1 else 0.0,
    )


@dataclass(frozen=True)
class PanelShape:
    """One lego: a fixed brick, identical everywhere it appears.

    A shape carries a fixed ``width_in`` AND a fixed ``height_in``. Height is NOT derived
    from width -- there is no aspect lock -- it is simply part of what this panel type is.
    Two panels of the same type are therefore the same size in every figure, and a figure's
    total height falls out of however many rows it stacks.

    Every COLUMN-level shape shares one width (see ``solve_column_grid``), which is what
    makes them interchangeable and fixes the panel letters' x-positions. A shape having a
    width of its own is exactly what breaks alignment.

    ``width_in``/``height_in`` are ``None`` for a free dimension: a ``schema`` has a free
    height (its art decides), and a whole-row shape has a free width (it fills the row span
    it is given). ``pair_gap_in``, when set, marks this shape as split into two halves --
    ``width_in`` is then EACH half's width -- separated by that gap. The inner gap is the
    shape's own business and matches nothing else; only the outer width has to agree.

    ``cell_ratios`` generalises that split to N cells of unequal size, which is what a
    whole-row shape needs (see ``free_row_shape``). When it is set, ``width_in`` is the
    WHOLE span rather than one cell's width, and ``pair_gap_in`` is the gap between adjacent
    cells. The two forms are exclusive: a pair leaves ``cell_ratios`` unset.

    ``labels_left``/``labels_right`` are the LABEL SIGNATURE: whether this type puts a
    y-axis on that outer edge. ``solve_column_grid`` sizes the gutters from these, so a
    ``double_figure`` (y-axis both sides) is what sets the paper's margins, not a
    ``landscape`` (y-axis on the left only). ``letters`` is how many panel letters the
    shape carries -- 2 for ``two_figures``, 1 for a ``double_figure`` of the same width.
    """

    width_in: float | None = None
    height_in: float | None = None
    pair_gap_in: float | None = None
    labels_left: bool = False
    labels_right: bool = False
    letters: int = 1
    cell_ratios: "tuple[float, ...] | None" = None


def row_height_in(shapes: Sequence[PanelShape]) -> float:
    """The fixed height shared by every fixed-height shape in ``shapes``.

    Raises if none of the shapes declares a height (pass the row's height directly to
    ``layout.grid``/``row_heights_in`` instead) or if they disagree (the shapes can't
    share a row as given). Call this to build a figure's own ``row_heights_in`` before the
    row's cell exists; ``shape_row`` re-derives the same value from the built cell and
    cross-checks it, so a later change that breaks this fails the build, not the render.
    """
    heights = {s.height_in for s in shapes if s.height_in is not None}
    if not heights:
        raise ValueError(
            "row_height_in: no shape here declares a fixed height_in; pass this row's "
            "height directly instead of deriving it from these shapes")
    if len(heights) > 1:
        raise ValueError(f"row_height_in: shapes disagree on height ({sorted(heights)})")
    return next(iter(heights))


def shape_row(fig: Figure, parent: SubplotSpec, shapes: Sequence[PanelShape], *,
             wspace_in: "float | None", reason: str) -> "list[Axes | tuple[Axes, Axes]]":
    """Build one row from named shapes placed left to right (see ``PanelShape``).

    Column width: each fixed-width shape gets exactly ``width_in``; at most one free-width
    shape (typically a schematic) gets whatever remains after the fixed-width shapes and
    the ``(len(shapes) - 1) * wspace_in`` gaps. Row height is read from ``parent``'s real,
    already-built size and cross-checked against every fixed-height shape here (they must
    agree with it, within 0.01in) -- the caller is expected to have sized this row via
    ``row_height_in(shapes)`` already; this is the "trust but verify" check that a later
    change to that didn't break, not the primary source of the height.

    ``wspace_in=None`` makes the *gap* the row's free variable instead of a shape's width:
    every shape must have a fixed width, and the gap between them is derived so they fill
    the row exactly. This is what lets a row built entirely from fixed-width shapes (e.g.
    two ``double_figure`` blocks) still fill the same span as a neighbouring row built with
    a free-width shape (e.g. ``schema`` + ``landscape``) -- both edges of both rows land on
    the same physical positions, by construction, instead of one row centring inside them.
    Exactly one of "the gap" or "one shape's width" is the row's free variable, never both.

    A shape with ``pair_gap_in`` set returns an ``(left_ax, right_ax)`` tuple for that slot
    instead of one ``Axes``, splitting its ``width_in`` into two halves by that gap.
    """
    W, H = fig.get_size_inches()
    box = parent.get_position(fig)
    cell_w, cell_h = box.width * W, box.height * H

    fixed_heights = {s.height_in for s in shapes if s.height_in is not None}
    if len(fixed_heights) > 1:
        raise ValueError(f"shape_row: shapes disagree on height ({sorted(fixed_heights)})")
    if fixed_heights:
        expected_h = next(iter(fixed_heights))
        if abs(cell_h - expected_h) > 0.01:
            raise ValueError(
                f"shape_row: parent cell is {cell_h:.3f}in tall but a shape here expects "
                f"{expected_h:.3f}in -- this row's row_heights_in wasn't built from "
                f"row_height_in(shapes)")

    def slot_width(s: PanelShape) -> float | None:
        """A shape's own OUTER row-slot width -- for a pair, that's both halves plus the
        internal gap between them (``width_in`` is documented as EACH half's width)."""
        if s.width_in is None:
            return None
        return 2 * s.width_in + s.pair_gap_in if s.pair_gap_in is not None else s.width_in

    free = [s for s in shapes if s.width_in is None]
    if len(free) > 1:
        raise ValueError("shape_row: at most one shape per row may have a free width_in")
    fixed_w = sum(w for s in shapes if (w := slot_width(s)) is not None)
    n_gaps = len(shapes) - 1

    if wspace_in is None:
        if free:
            raise ValueError(
                "shape_row: wspace_in=None (derive the gap) can't combine with a free-"
                "width shape -- exactly one of the gap or a shape's width is the row's "
                "free variable, never both")
        if n_gaps < 1:
            raise ValueError("shape_row: wspace_in=None needs at least 2 shapes to derive a gap between")
        wspace_in = (cell_w - fixed_w) / n_gaps
        if wspace_in <= 0:
            raise ValueError(
                f"shape_row: shapes' widths ({fixed_w:.3f}in) exceed the parent cell "
                f"({cell_w:.3f}in) -- can't derive a positive gap")
    else:
        free_w = cell_w - fixed_w - n_gaps * wspace_in
        if not free and abs(free_w) > 0.01:
            raise ValueError(
                f"shape_row: shapes' widths + gaps ({cell_w - free_w:.3f}in) don't fill "
                f"the parent cell ({cell_w:.3f}in) -- off by {free_w:.3f}in; this row's "
                f"shapes or wspace_in don't match its actual cell")
        if free and free_w <= 0:
            raise ValueError(f"shape_row: no room left for the free-width shape ({free_w:.3f}in)")

    col_ratios = [slot_width(s) if slot_width(s) is not None else free_w for s in shapes]
    sub = subgrid(fig, parent, 1, len(shapes), col_ratios=col_ratios, wspace_in=wspace_in,
                 reason=reason)

    axes: "list[Axes | tuple[Axes, Axes]]" = []
    for i, s in enumerate(shapes):
        if s.pair_gap_in is not None:
            inner = subgrid(fig, sub[0, i], 1, 2, wspace_in=s.pair_gap_in, reason=reason)
            axes.append((fig.add_subplot(inner[0, 0]), fig.add_subplot(inner[0, 1])))
        else:
            axes.append(fig.add_subplot(sub[0, i]))
    return axes


def landscape_shape(width_in: float, height_in: float, *,
                    labels_left: bool = True, labels_right: bool = False) -> PanelShape:
    """The 'landscape' building block: one column-width panel at a FIXED height.

    Both dimensions are given, never derived from one another: a panel type's height is
    part of what it is, so it does not move when the column width is re-solved.
    """
    return PanelShape(width_in=width_in, height_in=height_in,
                      labels_left=labels_left, labels_right=labels_right)


def pair_shape(block_width_in: float, height_in: float, pair_gap_in: float, *,
               labels_left: bool = True, labels_right: bool = False,
               letters: int = 1) -> PanelShape:
    """The building block behind both 'double_figure' (ONE panel letter, two halves, a
    y-axis on each OUTER edge) and 'two_figures' (TWO separately-lettered figures, one
    y-axis each). Both fill the same ``block_width_in``, which is what lets one replace
    the other in a row; they differ in ``letters``, in their label signature, and in
    ``pair_gap_in``, whose size is each shape's own business.
    """
    return PanelShape(width_in=(block_width_in - pair_gap_in) / 2, height_in=height_in,
                      pair_gap_in=pair_gap_in, labels_left=labels_left,
                      labels_right=labels_right, letters=letters)


def free_row_shape(row_span_in: float, cell_ratios: Sequence[float], inner_gap_in: float,
                   height_in: float, *, letters: int = 1) -> PanelShape:
    """The whole-row building block: one shape spanning every column, split into N cells.

    The SPLIT is the figure's to declare, because the art decides it and no column division
    suits two pieces of art with different natural aspects. The OUTER EXTENT is not: the row
    always fills ``row_span_in`` (``solve_column_grid``'s ``row_span_in``), so its edges land
    on exactly the lines the column shapes' edges land on. A free row's INTERNAL boundaries
    therefore do not align with the column boundaries above or below -- that is the price of
    the split being free, and it is deliberate; its outer edges agreeing is what still makes
    it look like part of the same figure.

    ``cell_ratios`` takes any number of cells, not two: a band of three pieces of art, or a
    row of panels with a colourbar on the end, is the same shape with more ratios.
    """
    if len(cell_ratios) < 2:
        raise ValueError("free_row_shape: a free row needs at least 2 cells; for a single "
                         "full-width panel use a plain PanelShape")
    return PanelShape(width_in=row_span_in, height_in=height_in, pair_gap_in=inner_gap_in,
                      letters=letters, cell_ratios=tuple(float(r) for r in cell_ratios))


def free_row_axes(fig: Figure, parent: SubplotSpec, shape: PanelShape, *,
                  reason: str) -> "list[Axes]":
    """Build one free row's cells from its shape (see ``free_row_shape``), left to right.

    The figure asks for the row by name and gets its cells back; the ratios and the inner
    gap travel with the shape instead of being retyped at each call site, which is what lets
    a second figure reuse the same band.
    """
    if shape.cell_ratios is None:
        raise ValueError("free_row_axes: this shape has no cell_ratios -- it is not a free "
                         "row (build it with free_row_shape)")
    sub = subgrid(fig, parent, 1, len(shape.cell_ratios), col_ratios=list(shape.cell_ratios),
                  wspace_in=shape.pair_gap_in, reason=reason)
    return [fig.add_subplot(sub[0, i]) for i in range(len(shape.cell_ratios))]


def free_row_cells_in(shape: PanelShape) -> "list[tuple[float, float]]":
    """Each cell's ``(width_in, height_in)`` in a free row, left to right.

    The same split ``free_row_axes`` builds, as plain numbers. A panel in a free row cannot
    get its size from ``cell_size_in``, which only answers for the row/column grid, so its
    standalone preview asks here instead and passes the answer to
    ``figkit.schematic.preview`` as ``cell_in``. Kept beside ``free_row_axes`` so the split
    is defined once.
    """
    if shape.cell_ratios is None:
        raise ValueError("free_row_cells_in: this shape has no cell_ratios -- it is not a "
                         "free row (build it with free_row_shape)")
    gap = shape.pair_gap_in or 0.0
    inner = shape.width_in - (len(shape.cell_ratios) - 1) * gap
    total = sum(shape.cell_ratios)
    return [(inner * r / total, shape.height_in) for r in shape.cell_ratios]


def solve_column_grid(canvas_w_in: float, label_stack_in: float, *, cols: int = 2,
                      safety_in: float = 0.02) -> "dict[str, Any]":
    """Solve the margins, the column gap and the one column width TOGETHER.

    This is the calculation the layout previously never did: it froze a column width and
    left each figure to invent margins around it, so no two figures shared a grid. Here the
    gutters come first, from what a y-axis label actually needs, and the column is whatever
    is left of its half of the figure.

    ``label_stack_in`` is the widest y-axis decoration (tick labels + ylabel) any shape in
    the catalog puts outside its frame -- measure it with ``measure_axis_stacks``, never
    with ``get_tightbbox``. Because any shape must be able to sit in any slot, each OUTER
    gutter holds one stack and the gap BETWEEN columns holds two (one shape's right-hand
    labels facing the next shape's left-hand ones).

    Returns the layout knobs plus ``column_width_in``, the ``column_x0_in`` positions (so
    panel letters are fixed), and ``row_span_in`` -- the full width a whole-row shape fills.
    """
    gutter = label_stack_in + safety_in
    column = (canvas_w_in - 2 * gutter - (cols - 1) * 2 * gutter) / cols
    if column <= 0:
        raise ValueError(
            f"solve_column_grid: label stacks ({label_stack_in:.4f}in each) leave no room "
            f"for {cols} columns in {canvas_w_in:.4f}in")
    x0 = [gutter + i * (column + 2 * gutter) for i in range(cols)]
    return {
        "margin_left_in": gutter,
        "margin_right_in": gutter,
        "wspace_in": 2 * gutter,
        "column_width_in": column,
        "column_x0_in": x0,
        "row_span_in": cols * column + (cols - 1) * 2 * gutter,
        "label_stack_in": label_stack_in,
    }


def solve_row_grid(below_stack_in: float, above_stack_in: float, *,
                   safety_in: float = 0.02) -> "dict[str, Any]":
    """Solve margin_top, margin_bottom and hspace TOGETHER, the vertical twin of
    ``solve_column_grid``. ``below_stack_in``/``above_stack_in`` are the worst-case below/
    above a row needs anywhere in the catalog -- measure with ``measure_row_stacks`` across
    every figure, never assume a bare panel letter is the tallest thing a row ever carries
    (see that function's docstring). Because any row can be the top or bottom one, or sit
    next to any other, margin_top holds one above-stack, margin_bottom holds one
    below-stack, and hspace -- the single gap GridSpec applies between every row pair --
    holds one of each: the tightest adjacent pair anywhere is a below-stack meeting an
    above-stack.
    """
    return {
        "margin_top_in": above_stack_in + safety_in,
        "margin_bottom_in": below_stack_in + safety_in,
        "hspace_in": below_stack_in + above_stack_in + safety_in,
    }


def measure_axis_stacks(ax: Axes) -> "tuple[float, float]":
    """How far this axes' Y-AXIS DECORATIONS reach outside its frame, (left, right) inches.

    Measures only the y tick labels and the ylabel, each by its own window extent.
    Deliberately NOT ``get_tightbbox``: that also sweeps up artwork, legends and panel
    letters, which is how a schematic panel once appeared to demand a 14mm label gutter and
    sized the whole paper off a picture. Call after ``fig.canvas.draw()``.
    """
    fig = ax.get_figure()
    W = fig.get_size_inches()[0]
    box = ax.get_position(original=True)
    x0, x1 = box.x0 * W, box.x1 * W
    left = right = 0.0
    artists = [t for t in ax.yaxis.get_ticklabels() if t.get_visible() and t.get_text()]
    if ax.yaxis.label.get_visible() and ax.yaxis.label.get_text():
        artists.append(ax.yaxis.label)
    for art in artists:
        bb = art.get_window_extent(fig.canvas.get_renderer())
        left = max(left, x0 - bb.x0 / fig.dpi)
        right = max(right, bb.x1 / fig.dpi - x1)
    return max(left, 0.0), max(right, 0.0)


def _merge_row_bands(entries: "Sequence[tuple[float, float, Any]]") -> "list[list[Any]]":
    """Merge ``(y0, y1, payload)`` entries whose y-ranges OVERLAP (transitively) into
    ``[y0, y1, [payloads]]`` bands. Deliberately overlap, not exact match: a panel whose own
    cell is a bit shorter than its row-mates (say, a small cosmetic shrink from
    ``adjust_frame``) still belongs to the same row as long as it occupies some of that
    row's vertical span -- requiring an exact match would instead see it as its own,
    doomed-to-fail one-panel row. The axes count per figure is small, so a simple
    fixed-point merge is plenty fast.
    """
    bands = [[y0, y1, [payload]] for y0, y1, payload in entries]
    changed = True
    while changed:
        changed = False
        for i in range(len(bands)):
            for j in range(i + 1, len(bands)):
                a, b = bands[i], bands[j]
                if a[0] < b[1] and a[1] > b[0]:          # overlap
                    a[0], a[1] = min(a[0], b[0]), max(a[1], b[1])
                    a[2].extend(b[2])
                    bands.pop(j)
                    changed = True
                    break
            if changed:
                break
    return bands


def measure_row_stacks(fig: Figure) -> "list[tuple[float, float, float, float]]":
    """For every ROW BAND (axes grouped by OVERLAPPING y-extent, see ``_merge_row_bands``),
    how far its X-AXIS DECORATIONS reach below it, and how far the tallest decoration ABOVE
    it reaches.

    Returns a list of ``(y0_in, y1_in, below_in, above_in)``, ordered top to bottom.
    ``below`` is the x tick labels + xlabel, each by its own window extent -- the vertical
    twin of ``measure_axis_stacks``. ``above`` is deliberately NOT a fixed "letter height"
    constant: it sweeps every axes' own title AND every figure-level text (panel letters
    from ``place_panel_letters``, a ``pair_title``, a hand-placed equation like
    ``figure_feynman``'s "Y = ...") that falls in the gap strictly between this row and the
    row above it (or the canvas top, for the topmost row), and takes the tallest. A subplot
    title or an equation placed above a row can need MORE room than a bare panel letter --
    measuring only the letter would silently let those clip.
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()

    entries = [(ax.get_position(original=True).y0 * H,
               ax.get_position(original=True).y1 * H, ax) for ax in fig.axes]
    bands = _merge_row_bands(entries)              # overlap, not exact match -- see its docstring

    rows = []
    for y0, y1, axes_here in bands:
        x0 = min(a.get_position(original=True).x0 for a in axes_here) * W
        x1 = max(a.get_position(original=True).x1 for a in axes_here) * W
        below = 0.0
        for ax in axes_here:
            arts = [t for t in ax.xaxis.get_ticklabels() if t.get_visible() and t.get_text()]
            if ax.xaxis.label.get_visible() and ax.xaxis.label.get_text():
                arts.append(ax.xaxis.label)
            for a in arts:
                bb = a.get_window_extent(rend)
                below = max(below, y0 - bb.y0 / fig.dpi)
        rows.append([y0, y1, x0, x1, below, 0.0])
    rows.sort(key=lambda r: -r[1])              # top to bottom

    candidates = []
    for ax in fig.axes:
        if ax.title.get_visible() and ax.title.get_text():
            candidates.append(ax.title.get_window_extent(rend))
    for t in fig.texts:
        if t.get_text():
            candidates.append(t.get_window_extent(rend))

    for i, row in enumerate(rows):
        y0, y1, x0, x1, _below, _ = row
        gap_top = rows[i - 1][0] if i > 0 else H     # canvas top for the topmost row
        for bb in candidates:
            cx = (bb.x0 + bb.x1) / 2 / fig.dpi
            if not (x0 - 0.35 <= cx <= x1 + 0.35):
                continue                             # not over this row
            top, bot = bb.y1 / fig.dpi, bb.y0 / fig.dpi
            if bot >= y1 - 1e-6 and top <= gap_top + 1e-6:
                row[5] = max(row[5], top - y1)
    return [(r[0], r[1], r[4], r[5]) for r in rows]


def square_pair(side_in: float, pair_gap_in: float) -> PanelShape:
    """The 'square pair' building block: two exactly-square sub-panels (height == width),
    for content like heatmaps where an unequal aspect would distort it. ``side_in`` is
    solved by the caller from its own row's constraints -- see figure_feynman for a worked
    example (the side is coupled with a neighbouring aspect-locked panel's width, solved
    together from the row's total usable width).
    """
    return PanelShape(width_in=side_in, height_in=side_in, pair_gap_in=pair_gap_in)


NATURE_WIDTH_MM = 183.0        # Nature's double-column figure width
NATURE_MAX_DEPTH_MM = 247.0    # "The full depth of the page is 247 mm."
                               # -- Nature, Guide to preparing final artwork


def check_label_gutters(fig: Figure, *, tol_in: float = 0.005) -> None:
    """Prove the declared gutters against the real ink: no y-axis label may cross a
    neighbouring panel's frame or leave the canvas.

    This is what makes the grid self-proving. Change a tick format or a font and the build
    fails here, naming the offender and the shortfall, instead of clipping silently in
    print (a 0.195in overhang once cost this paper a row of tick numbers) or quietly
    pushing panels out of alignment. Twin axes are included -- a ``double_figure``'s outer
    y-axis is usually a ``twinx``, and measuring only the base axes is precisely the
    mistake that produced a bogus clearance here before.
    """
    fig.canvas.draw()
    W, H = fig.get_size_inches()
    cells = []
    for ax in fig.axes:
        box = ax.get_position(original=True)
        left, right = measure_axis_stacks(ax)
        cells.append((ax, box.x0 * W, box.x1 * W, box.y0 * H, box.y1 * H, left, right))

    problems: list[str] = []
    for ax, x0, x1, y0, y1, left, right in cells:
        if x0 - left < -tol_in:
            problems.append(
                f"a y-axis label runs {left - x0:.4f}in off the LEFT of the canvas "
                f"(needs margin_left >= {left:.4f}in)")
        if x1 + right > W + tol_in:
            problems.append(
                f"a y-axis label runs {x1 + right - W:.4f}in off the RIGHT of the canvas "
                f"(needs margin_right >= {right:.4f}in)")
        for other, ox0, ox1, oy0, oy1, _, _ in cells:
            if other is ax or min(y1, oy1) - max(y0, oy0) <= 0:
                continue                        # not in the same band -> cannot collide
            if abs(ox0 - x0) < 1e-9 and abs(ox1 - x1) < 1e-9:
                continue                        # a twin of this same cell
            if ox0 >= x1 and x1 + right > ox0 + tol_in:
                problems.append(
                    f"a right-hand y-axis label crosses the next panel's frame by "
                    f"{x1 + right - ox0:.4f}in (gap holds {ox0 - x1:.4f}in, label needs "
                    f"{right:.4f}in)")
            if ox1 <= x0 and x0 - left < ox1 - tol_in:
                problems.append(
                    f"a left-hand y-axis label crosses the previous panel's frame by "
                    f"{ox1 - (x0 - left):.4f}in (gap holds {x0 - ox1:.4f}in, label needs "
                    f"{left:.4f}in)")
    if problems:
        raise ValueError("layout.check_label_gutters: " + "; ".join(sorted(set(problems))))


def check_row_spans(fig: Figure, *, margin_left_in: float, margin_right_in: float,
                    tol_in: float = 0.005, axes: "Sequence[Axes] | None" = None) -> None:
    """Prove every row's OUTER extent lands on the paper's shared column grid.

    Groups axes cells into row bands by overlapping y-extent (see ``_merge_row_bands``) and
    checks that each band's leftmost cell starts at ``margin_left_in`` and its rightmost
    cell ends at ``canvas_w - margin_right_in``. This holds for a plain column-lego row (its
    one or two cells already start/end there) as much as for a free row
    (``free_row_shape``): a free row's SPLIT is the figure's own business, but its two outer
    edges are not, and this is what makes it look like it belongs to the same figure set.
    Pass the paper's shared ``COLUMN_GRID`` margins, not the figure's own declared ones --
    checking a figure against numbers it chose itself would always pass and prove nothing.

    ``axes`` restricts the check to a subset of the figure's axes (default: every axes, the
    original behaviour) -- for a figure with one band that deliberately doesn't reach the
    shared margin (a documented, computed reserve, not a mistake), call this once per band
    with each band's own expected margins, rather than loosening the check for everyone.
    """
    fig.canvas.draw()
    W, H = fig.get_size_inches()
    entries = []
    for ax in (fig.axes if axes is None else axes):
        box = ax.get_position(original=True)
        entries.append((box.y0 * H, box.y1 * H, (box.x0 * W, box.x1 * W)))
    bands = _merge_row_bands(entries)

    expected_left = margin_left_in
    expected_right = W - margin_right_in
    problems: list[str] = []
    for y0, y1, cells in bands:
        left = min(x0 for x0, _ in cells)
        right = max(x1 for _, x1 in cells)
        if abs(left - expected_left) > tol_in:
            problems.append(
                f"row at y={y0:.3f} starts at {left:.4f}in, expected {expected_left:.4f}in "
                f"(margin_left={margin_left_in:.4f}in)")
        if abs(right - expected_right) > tol_in:
            problems.append(
                f"row at y={y0:.3f} ends at {right:.4f}in, expected {expected_right:.4f}in "
                f"(margin_right={margin_right_in:.4f}in)")
    if problems:
        raise ValueError("layout.check_row_spans: " + "; ".join(sorted(set(problems))))


def check_row_gutters(fig: Figure, *, margin_top_in: float, margin_bottom_in: float,
                      hspace_in: float, tol_in: float = 0.005) -> None:
    """Prove the declared vertical gutters against the real ink -- the vertical twin of
    ``check_label_gutters``. Rows stack strictly top to bottom, so unlike the horizontal
    check there is no side-by-side crossing to test: the topmost row's ABOVE decoration
    must fit in ``margin_top``, the bottom row's BELOW decoration must fit in
    ``margin_bottom``, and every adjacent pair's below+above must fit in the one shared
    ``hspace`` (GridSpec applies a single hspace to every row gap in the figure). Pass the
    paper's shared solved values, not the figure's own declared ones -- same reasoning as
    ``check_row_spans``.
    """
    rows = measure_row_stacks(fig)              # top to bottom
    problems: list[str] = []
    top_above = rows[0][3]
    if top_above > margin_top_in + tol_in:
        problems.append(
            f"top row needs {top_above:.4f}in above but margin_top is "
            f"{margin_top_in:.4f}in")
    bottom_below = rows[-1][2]
    if bottom_below > margin_bottom_in + tol_in:
        problems.append(
            f"bottom row needs {bottom_below:.4f}in below but margin_bottom is "
            f"{margin_bottom_in:.4f}in")
    for i in range(len(rows) - 1):
        need = rows[i][2] + rows[i + 1][3]
        if need > hspace_in + tol_in:
            problems.append(
                f"row gap {i} needs {need:.4f}in (below {rows[i][2]:.4f} + above "
                f"{rows[i + 1][3]:.4f}) but hspace is {hspace_in:.4f}in")
    if problems:
        raise ValueError("layout.check_row_gutters: " + "; ".join(problems))


def check_nature_dimensions(fig: Figure, *, width_mm: float = NATURE_WIDTH_MM,
                            max_depth_mm: float = NATURE_MAX_DEPTH_MM,
                            tol_mm: float = 0.5) -> None:
    """Refuse a figure that is not the journal's column width, or deeper than its page."""
    w_mm, h_mm = (d * MM_PER_IN for d in fig.get_size_inches())
    if abs(w_mm - width_mm) > tol_mm:
        raise ValueError(
            f"layout.check_nature_dimensions: figure is {w_mm:.2f}mm wide, "
            f"must be {width_mm:.2f}mm")
    if h_mm > max_depth_mm + tol_mm:
        raise ValueError(
            f"layout.check_nature_dimensions: figure is {h_mm:.2f}mm deep, "
            f"exceeds the {max_depth_mm:.2f}mm page depth")


_SHAPE_REGISTRY: "dict[str, PanelShape]" = {"schema": PanelShape()}   # schema is the one
                                            # universal, parameter-free block: both
                                            # dimensions free, always content-specific


def register_shape(name: str, shape: PanelShape) -> None:
    """Register (or override) a named shape for your project, typically the result of one
    of ``landscape_shape``/``pair_shape``/``square_pair`` called with your own canvas
    numbers. Figures then select shapes by name (``get_shape``) instead of each
    re-deriving or hand-copying one.
    """
    _SHAPE_REGISTRY[name] = shape


def get_shape(name: str) -> PanelShape:
    """A previously registered named shape."""
    if name not in _SHAPE_REGISTRY:
        raise KeyError(f"no shape registered as {name!r}; registered: {sorted(_SHAPE_REGISTRY)}")
    return _SHAPE_REGISTRY[name]


def registered_shapes() -> "dict[str, PanelShape]":
    """The LIVE catalog: every shape registered so far, and any registered afterwards.

    A project holds on to this as its ``SHAPES``, so a shape it registers on top of the
    standard set (see ``figkit.legos``) shows up there without re-fetching.
    """
    return _SHAPE_REGISTRY


def cell_size_in(cfg: Mapping[str, Any], row: int = 0, col: int = 0) -> "tuple[float, float]":
    """Physical size (inches) of grid cell (row, col) — a schematic panel's design size.

    Defaults to the top-left cell. A schematic's standalone preview renders at this
    size so it matches the panel placed in the figure (see figkit.schematic.preview).
    """
    g = _geometry(cfg["canvas"], cfg["layout"])
    return (g["col_w"][col], g["row_h"][row])


def place_panel_letters(fig: Figure, axes: Mapping[str, Axes], *,
                        dx_in: float = 0.15, dy_in: float = 0.07,
                        shifts: "Mapping[str, tuple[float, float]] | None" = None,
                        reason: str | None = None,
                        label_style: "Mapping[str, Any] | None" = None,
                        **overrides: Any) -> None:
    """Draw a panel letter at each panel's grid-cell top-left, inset by fixed physical amounts.

    The anchor is the axes' **grid cell** (``get_position(original=True)``), NOT its drawn
    box. This matters for aspect-locked schematic panels: matplotlib shrinks such an axes
    inside its cell to preserve the aspect ratio and (by default) centres it, so two
    schematics of different aspect in the same band would otherwise put their letters at
    different heights. Anchoring to the cell keeps every letter aligned regardless of each
    panel's aspect or art anchor. A frame moved with ``adjust_frame`` updates
    the original position too, so the letter still follows a deliberately relocated frame —
    place letters AFTER any such adjustment. Physical insets keep letters at the same
    apparent position and size in every figure.

    A single letter can be nudged from that auto-aligned position with
    ``shifts={"a": (dx_in, dy_in)}`` (inches; + = right / up). This is an opt-in *local*
    adjustment for the rare case where one letter collides with a tall title or busy panel;
    every un-shifted letter stays auto-aligned, so the default never drifts. A non-empty
    ``shifts`` breaks the house alignment for those letters, so it must carry a ``reason=``
    at the call site, like every other exception in this module.
    """
    if shifts and not reason:
        raise ValueError(
            f"layout.place_panel_letters: shifting letter(s) {sorted(shifts)} breaks the "
            f"house alignment; add reason='...' saying why (e.g. panel c's letter collides "
            f"with a tall title).")
    W, H = fig.get_size_inches()
    fig.canvas.draw()
    shifts = shifts or {}
    for label, ax in axes.items():
        p = ax.get_position(original=True)
        sx, sy = shifts.get(label, (0.0, 0.0))
        panel_label(fig, label, p.x0 - dx_in / W + sx / W, p.y1 + dy_in / H + sy / H,
                    label_style=label_style, **overrides)


def adjust_frame(
    ax: Axes,
    *,
    dx_in: float = 0.0,
    dy_in: float = 0.0,
    dwidth_in: float = 0.0,
    dheight_in: float = 0.0,
    reason: str,
) -> None:
    """Move or resize a panel's alignment frame after drawing.

    This is the rare frame-level exception, used when the panel itself needs a
    redistributed layout slot, as in the robotics top row. Panel letters should be
    placed *after* all frame adjustments, so they attach to the final frame.

    For ordinary schematic tuning, prefer ``schematic.place_framed_image`` so only
    the art moves and the frame/letters remain aligned.
    """
    if not reason:
        raise ValueError("layout.adjust_frame needs reason='...' for the frame exception")
    fig = ax.figure
    W, H = fig.get_size_inches()
    p = ax.get_position()
    ax.set_position(
        (
            p.x0 + dx_in / W,
            p.y0 + dy_in / H,
            p.width + dwidth_in / W,
            p.height + dheight_in / H,
        ),
        which="both",
    )
