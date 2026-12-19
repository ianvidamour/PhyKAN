# Plan — moving white out of the column gutter, and the primitives we still lack

Status: **agreed design, not implemented.** Written 2026-08-06 at the end of a design
discussion. Nothing in `figkit/` has been changed for it yet.

## What started this

A figure built from two `landscape` legos looked airy: the two panels sat 0.94 in apart
and the space read as a mistake rather than a choice. The first instinct was to shrink the
column gutter. That is not available on its own — the canvas is fixed, so shrinking the
gutter while holding the margins simply widens every column and resizes the whole catalog.

## What the measurement showed

Before designing anything, `layout.measure_axis_stacks` was run over every axes of
`examples/lego_figure_mixed`. What a y-axis actually needs outside its frame:

| content | tick numbers alone | tick numbers + ylabel |
|---|---|---|
| integer ticks (`-1, 0, 1`) | 0.1828 in | 0.3283 in |
| decimal ticks (`-0.01, 0.00, 0.01`) | 0.2953 in | 0.4408 in |

`LABEL_STACK_IN = 0.45` is therefore very nearly correct for realistic content (0.4408),
and the gutter of 0.94 in is not too generous. **The example's curves were too small.** A
layout tuned against `-1, 0, 1` flatters itself, because integer ticks are the narrowest
labels a y-axis can carry.

Two defects had been hiding behind that toy content, and both are now fixed:

- `examples/lego_figure_mixed` put a ylabel on the inner half of a `two_figures`, whose
  inner gap is documented in `figkit/legos.py` as holding "the second figure's own y tick
  numbers" — numbers, not a label as well.
- `SPECTRUM_BAND_GAP_IN` was an independently chosen 0.20 in, below the 0.2953 in its own
  cells need. It now takes `legos.TWO_FIGURES_GAP_IN` by reference, because it has the
  identical job: separate two panels where the right-hand one prints y tick numbers.

The example's curves now carry `AMPLITUDE = 0.01` so its ticks are decimals, and the
gutters are visibly earned rather than merely large.

## Part 1 — the `tighten_in` knob

One paper-level number. It moves white **out of the middle and to the outside**:

```
margin = unit + tighten/2
gutter = 2·unit − tighten            # unit = label_stack_in + safety_in
column = unchanged
canvas = unchanged                   # 2·margin + 2·column + gutter is conserved
```

Because the column width never moves, every registered lego keeps its exact registered
size. No brick is resized, and the panel letters shift with their own row.

**The ceiling is measured, the choice is the author's.** A gutter must still hold what it
actually contains, which `measure_axis_stacks` already reports. The surplus is what may be
moved outward:

```
tighten_max = 2·unit − (widest right-hand stack + widest left-hand stack in that gutter)
```

- In `lego_figure_mixed`, both sides of the column gutter carry a full stack, so the
  surplus is 0.94 − 0.8816 = **0.058 in**. Effectively nothing, and correctly so.
- In a figure built only from `landscape` legos, one stack sits in a gutter sized for two,
  leaving 0.94 − 0.4408 ≈ **0.50 in** on the table.

That second case is the whole point, and it is the "exception when the figure has no
`double_figure`" identified at the start of the discussion — now a computed number rather
than a judgement call. The build prints each gutter's occupancy and its surplus; the author
picks any value from 0 to the ceiling, by eye; the framework refuses anything beyond it and
says which panel set the limit.

## Part 2 — the compact band, which costs nothing

`row_span_in = canvas − 2·margin`, so it shrinks by exactly `tighten`, half off each side.
Row legos already build from `COLUMN_GRID["row_span_in"]`. A three-panel band therefore
inherits the inset automatically: its cells are drawn smaller, symmetrically, and its outer
edges still land on the same lines as the column edges above it. `check_row_spans` needs no
change and stays strict.

This is what "compact" meant, and it falls out of Part 1 with no code of its own.

A band-only inset — three panels drawn narrower *than* the columns rather than with them —
is a different intent and is deliberately **not** in this plan. Build it when a figure
actually wants it. Note for that day: `check_row_spans` already provides for it, via its
`axes=` argument, "for a figure with one band that deliberately doesn't reach the shared
margin (a documented, computed reserve, not a mistake)".

## Part 3 — the primitives we do not have yet

Open, not designed. The catalog currently offers exactly two split blocks:

| lego | inner gap | what that gap holds |
|---|---|---|
| `double_figure` | 0.158 in | ticks only; the halves' inner edges are quiet |
| `two_figures` | 0.351 in | the right-hand figure's y tick numbers |

Neither serves a pair whose two halves each need a **full** y stack — numbers *and* a
label. That needs ≈0.44 in of inner gap, and no brick offers it. In the original figures
this never arose because panels sharing a row shared an x-axis and carried one y-axis
between them, which is exactly why they fit.

The open questions, for a later session:

- A third split block for two halves that each carry a full y stack. Its inner gap is
  ≈2×0.44 in if both label inward, which eats enough of the column that the halves may be
  too narrow to be worth having. Worth computing before designing.
- How the answer changes with cell count. Two, three and four cells across one column are
  different problems, and the cells may need different heights rather than only different
  widths.
- Whether these belong in `figkit/legos.py` or in a project's own theme. The promotion path
  in `figkit/README.md` applies: a brick moves into the kit when a **second project** wants
  it, not merely a second figure.

## Rough scope for Parts 1 and 2

- `layout.solve_column_grid` gains `tighten_in: float = 0.0`, and refuses a value above the
  measured ceiling with a message naming the constraint, in the style of the existing
  "leaves no room for N columns" refusal.
- `legos.two_column_set` passes it through, so a theme sets it in one place.
- One reporting helper that prints each gutter's occupancy and surplus.
- `tests/demo_figure` gains a case for the new refusal, alongside the other
  reason-enforcement checks.

Nothing else moves: margins, `wspace_in`, `row_span_in` and the panel letters all come from
the solved dict, which every caller already reads. Default `0.0` leaves every existing
figure byte-identical.
