# figkit — a no-install plotting/layout kit

figkit is the reusable mechanics AND the reusable defaults behind a set of figures:
geometry, style, drawing helpers, and a standard panel-shape catalog. It is
copy-paste-and-run — no `pip install`, no `pyproject.toml`, no editable install. A figure
reaches it through the `sys.path` header at the top of its `make_figure.py` (see
`figures/_template/make_figure.py` for the exact header to copy).

A project (a paper, a report, a talk) supplies its own thin design layer on top (see
`examples/lego_theme.py` for a small, complete worked example): the journal canvas it
targets, one number measured from its own content, its typography, and any panel shape
only it needs. figkit never assumes project content; it provides the machinery AND a
standard set of defaults a project may adopt, override, or extend.

**Where a number belongs.** A number lives in figkit if the next project would want the
same one — a brick's fixed height, a named journal width, a generic font size. It lives in
the project's own design layer if it was measured from *that* project's content. Only one
geometry number is ever in the second class: the y-axis label-stack width the whole grid
solves from (see "Solving the grid" below) — everything else about the grid follows from it.

## Module map

| module | what it's for |
|---|---|
| `bootstrap` | Sets `MPLCONFIGDIR` before Matplotlib is imported anywhere, so builds don't touch the user's home cache. Imported first by `figkit/__init__.py`. |
| `config` | The manifest gate: reads a figure's `figure.toml` into a validated dict, fills framework defaults, and enforces that any geometry knob departing from its default carries a `<knob>_reason`. |
| `layout` | All geometry MECHANISM: canvas/grid construction, nested subgrids, the panel-shape system (below), panel letters, and the post-draw frame exception. |
| `legos` | The standard panel-shape CATALOG built on `layout`'s mechanism (below) — the DEFAULT brick sizes and named journal canvas widths, usable directly or overridden. |
| `schematic` | Framed art placement and standalone panel previews, so a schematic's preview matches its real in-figure size. |
| `plotting` | Shared drawing helpers used by more than one figure — bands, log-axis styling, run aggregation, panel labels. |
| `style` | Generic visual defaults (line weights, colours, font sizes) a project can adopt or override. |
| `palettes` | A colour inventory named by hue. Projects assign scientific meaning to colours in their own design layer — figkit carries no method- or paper-specific identity. |
| `tables` | Reads a committed TSV of per-run observations into dicts, so a plotter takes its numbers from a human-readable file rather than from raw data or a binary. |
| `modload` | Loads a figure-local module (e.g. a panel renderer) by file path, so nothing depends on `sys.path` ordering. |

## The core workflow

```python
fig = layout.new_figure(cfg)              # sized from cfg["canvas"]/["layout"]
gs = layout.grid(fig, cfg["layout"])      # margins/gaps -> a GridSpec
ax = fig.add_subplot(gs[0, 0])            # draw normally
...
layout.place_panel_letters(fig, {"a": ax, ...})
fig.savefig(out, facecolor="white")       # exact size — never bbox_inches="tight"
```

Canvas width is declared; height is `auto` by default, derived from the layout (margins,
gaps, row/column ratios, panel aspect) unless a figure fixes it with a reason. `grid`
handles a figure's outer rows/columns; `subgrid` nests a further split inside one cell
(a pair, a sub-band) with its own inch-denominated gaps.

### Building blocks: legos

A repeating panel *type* is a **lego**: a fixed width AND a fixed height, identical
everywhere it appears. Height is never derived from width — no aspect lock — so re-solving
the grid moves no figure's height. A figure's total height is just its stacked rows.

`layout` provides the mechanism (`PanelShape`, the recipes below, the register/get
catalog) with no project-specific numbers. `legos` builds the STANDARD catalog on top of
that mechanism, at house-style sizes — the ones a second project would also want. A project
adopts `legos`' catalog wholesale via `legos.two_column_set(...)` (see "Solving the grid"),
then registers any brick of its own on top, in its own design layer.

There are two design levels, and only one guarantees alignment.

**Column level.** Every lego here is one column wide — *half the figure*, minus the label
gutters it shares. They are all the same width, which is what makes them interchangeable
and fixes the panel letters' x-positions. A lego having a width of its own is exactly what
breaks alignment.

- **`schema`** — a schematic slot: column width, free height (its art decides).
- **`landscape_shape(width_in, height_in)`** — one result panel; a y-axis on the left.
- **`pair_shape(block_width_in, height_in, pair_gap_in, labels_right=, letters=)`** —
  splits a column into two halves. The geometry behind both a *double figure* (ONE letter,
  a y-axis on each OUTER edge — e.g. a full-trial/zoom pair) and *two figures* (TWO
  separately lettered figures, one y-axis each). Both fill the same column, so one can
  replace the other in a row; they differ in `letters`, in the label signature, and in
  their inner gap. **An inner gap is each lego's own business and matches nothing else** —
  only the outer width has to agree.
- **`square_pair(side_in, pair_gap_in)`** — two exactly-square halves, for content like
  heatmaps that an unequal aspect would distort.

`legos.two_column_set` registers `landscape`, `double_figure` and `two_figures` at house
sizes; `legos.NATURE_DOUBLE_COLUMN`/`NATURE_SINGLE_COLUMN` are the two Nature canvas widths.

**Row level.** A whole-row lego spans every column, over any number of cells (a band of
two pieces of art, a panel plus two heatmaps plus a colourbar). Its split is the figure's
to declare, because the art decides it; only its outer edges land on the column grid. Its
*internal* boundaries therefore do not align with the column boundary — that is the price
of the split being free, and it is deliberate.

- **`free_row_shape(row_span_in, cell_ratios, inner_gap_in, height_in, letters=)`** — an
  N-cell whole-row brick. `row_span_in` is `solve_column_grid`'s `row_span_in`, so the row's
  outer edges land where the column legos' do. Build it with **`free_row_axes(fig, parent,
  shape, reason=)`**, which returns the cells' axes left to right.

### Solving the grid

The margins, the column gap and the one column width are solved **together**, from what a
y-axis label actually needs. Sizing a column first and letting each figure invent margins
around it is how figures end up on grids that don't match:

```python
grid = layout.solve_column_grid(canvas_width_in, label_stack_in)
# -> margin_left_in, margin_right_in, wspace_in, column_width_in, column_x0_in, row_span_in
```

`label_stack_in` is the widest y-axis decoration any lego puts outside its frame. Measure
it with **`measure_axis_stacks(ax)`**, which reads only the tick labels and the ylabel —
*never* `get_tightbbox`, which also sweeps up artwork, legends and panel letters, and will
happily let a schematic panel size your whole paper. Because any lego must fit any slot,
each outer gutter holds one stack and the gap between columns holds two.

A project gets the whole standard catalog registered at that column width in one call:

```python
# examples/lego_theme.py (a full working version of this pattern)
from figkit import legos
COLUMN_GRID, SHAPES = legos.two_column_set(legos.NATURE_DOUBLE_COLUMN, LABEL_STACK_IN)
```

and registers any brick that is specific to this project, on top:

```python
layout.register_shape("spectrum_band", layout.free_row_shape(
    COLUMN_GRID["row_span_in"], (1.0, 1.0, 1.0), 0.20, 1.20, letters=3))
```

**Promotion path.** A layout used once is built inline in the figure. Used a second time in
the same project, it is registered in that project's own design layer, as above. Wanted by a
*second* project, it moves into `figkit/legos.py` — that is the point at which it stops being
one project's number and becomes a shared default. A project never edits `figkit/` to size
its own figures; it only edits `figkit/` to add a brick the next project should also get.

Figures then select legos by name and read both dimensions from them — the row height from
`shape.height_in`, a pair's inner split from `shape.pair_gap_in` — and build with the
ordinary `grid`/`subgrid`. Nesting a pair inside the same cell its neighbour above occupies
is what makes two rows share a grid, so their edges cannot drift. `examples/lego_figure_waves/`
and `examples/lego_figure_spectrum/` are a complete, runnable pair demonstrating exactly
this — two figures, one shared grid, checked at build time.

### Solving the vertical axis

The same treatment, on the other axis. `margin_top`, `margin_bottom` and `hspace` are
solved **together** from what a row's own decorations need, exactly like the column grid:

```python
row_grid = layout.solve_row_grid(row_below_stack_in, row_above_stack_in)
# -> margin_top_in, margin_bottom_in, hspace_in
```

`row_below_stack_in` is the tallest x-axis decoration (tick labels + xlabel) any row puts
below it; `row_above_stack_in` is the tallest decoration any row puts above it. Measure both
with **`measure_row_stacks(fig)`**, which sweeps every axes' own title AND every
figure-level text — a panel letter, a `pair_title`, a hand-placed equation — landing in the
gap above each row. A subplot title or an equation can need MORE room than a bare panel
letter, and measuring only the letter would silently let those clip. Because GridSpec
applies one `hspace` to every row gap in a figure, `hspace` holds one below-stack meeting
one above-stack — the same "any two must fit together" reasoning as `wspace`.

A figure whose own worst transition still fits inside the solved values needs no exception
at all; `check_row_gutters` (below) proves this against its real ink rather than trusting
the arithmetic.

### Proving it

Declared numbers stay declared, but every build checks them against the real ink:

- **`check_label_gutters(fig)`** — no y-axis label may cross a neighbouring panel's frame
  or leave the canvas. Twin axes included: a double figure's outer y-axis is usually a
  `twinx`, and measuring only the base axes is a classic way to get a bogus clearance.
- **`check_row_spans(fig, margin_left_in=, margin_right_in=, axes=)`** — every row's outer
  extent, a plain column-lego row or a free row, lands on the shared column grid. `axes`
  (optional) scopes the check to a subset of the figure's axes, for a figure with more than
  one band under different expectations.
- **`check_row_gutters(fig, margin_top_in=, margin_bottom_in=, hspace_in=)`** — the vertical
  twin of `check_label_gutters`: the top row's above-decoration fits `margin_top`, the
  bottom row's below-decoration fits `margin_bottom`, every adjacent pair fits `hspace`.
- **`check_nature_dimensions(fig)`** — the canvas is a legal journal size (for Nature,
  183 mm wide and within the 247 mm page depth).

Change a tick format, a font, or add a title and the build fails, naming the gutter and the
shortfall, instead of clipping silently in print.

## The `reason=` exception convention

Any departure from a default — a `figure.toml` knob, a `layout.grid`/`subgrid` override,
a shifted panel letter, a post-draw frame move (`layout.adjust_frame`) — must carry a short
`reason` saying why. `config.load` and every override point in `layout` refuse the call
without one. The mechanism is uniform: if a figure departs from the house layout, it says
why at the call site, not as a silent magic number.

## Where to look

- [`examples/minimal_figure/`](../examples/minimal_figure/) — the smallest complete figure.
- [`examples/lego_theme.py`](../examples/lego_theme.py) +
  [`examples/lego_figure_waves/`](../examples/lego_figure_waves/) +
  [`examples/lego_figure_spectrum/`](../examples/lego_figure_spectrum/) — a small worked
  project: one shared design layer, two figures, demonstrating every lego (column and row
  level) and the checks that prove they share one grid.
- [`tests/demo_figure/`](../tests/demo_figure/) — the full worked example of the core
  mechanics (subgrids, schematics, colourbars, run selection, and the geometry/refusal
  self-checks); run it after any figkit change:
  ```bash
  python tests/demo_figure/make_figure.py
  ```
- `specs/PROJECT_DESIGN.md` — the ownership rule for where a value belongs (figkit
  vs. the project layer vs. one figure's exception) and the brick promotion path.
- `specs/CODE_SPECIFICATION.md` — the house rules for a figure's directory shape.
