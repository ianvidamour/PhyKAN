# figkit lineage — read this before copying figkit into a new project

figkit is **vendored, not installed**. Each paper keeps its own copy. This file travels
inside `figkit/`, so whichever repository you are reading it in, it tells you where this
copy came from and how to carry it forward.

**You are reading it in the standalone figkit repository.** This is the kit's public home:
the place to learn it from, and the place a new paper copies out of. It is not where the
code is developed — see "How versions flow" below.

## What to copy

The kit is two directories, not one. Copy both:

| directory | why it must come too |
|---|---|
| `figkit/` | the code |
| `tests/demo_figure/` | the regression suite that PROVES the code works — it builds a figure, measures the rendered geometry against its manifest, and checks the reason-enforcement refusals. Copy the code without this and the new project inherits an unverified kit. |

**Teaching examples are deliberately NOT part of the unit.** They live only here, in the
standalone repository. A paper repository carries the code and the proof that it works,
nothing else — shipping tutorials alongside them would suggest the paper holds a second
version of the kit, and there is only ever one. Someone who wants to learn figkit comes
here; someone reading a paper repository wants to reproduce that paper's figures. The rule
is: keep what does a job, drop what only explains — which is exactly why
`tests/demo_figure/` stays and an example figure does not.

Run the regression suite immediately after copying, before writing anything:

```bash
conda run -n <env> python tests/demo_figure/make_figure.py    # exits non-zero on failure
```

A project also needs its own thin design layer on top — a `paper_design.py` that names that
paper's shapes, palette and label style. That file is the project's, not figkit's: it does
**not** get copied forward unchanged.

## How versions flow

**Forward only.**

- A paper under active development is where figkit improves. Doing real figures is what
  exposes the bugs and the missing pieces, so the live paper leads.
- This standalone repository **follows** the live paper. It is synced from whichever paper
  currently leads, so that what people learn from and copy out of is current.
- When a paper is published and its reviews are done, its repository is **frozen**. Its
  figkit copy stays exactly as it shipped, so the published figures keep reproducing.
- Improvements made in a later paper are **never back-ported** into a frozen one. Changing
  a closed paper's figkit risks changing figures that are already in print.

So there is no single permanent "leader". The leader is whichever paper is currently being
written, leadership passes forward when that paper freezes, and this repository is kept in
step with it.

## Lineage

Append one row per copy-forward or sync. Record where the copy came from, so any future
reader can trace this code back.

| copied into | from | commit | date |
|---|---|---|---|
| `PhyKAN` (origin of the kit) | — | `89f8ad9` | 2026-08-06 |
| this repository | `PhyKAN` | `2e78234` | 2026-08-28 |

## Changes, and which paper drove them

One line per change. This is also the record that answers "is it stable yet?" — see below.

- **PhyKAN** — origin. Layout/grid solver, lego catalog, manifest gate with `reason=`
  enforcement, schematic helpers, table reader, style/palettes.
- **PhyKAN, 2026-08-28 sync** — `tables.py` (was absent here); `plotting.median_band`, the
  paper's one spread convention; `log_y` on the log panel styler; coloured segments in
  `pair_title`; `config.size_filter` for `"auto"`-or-list size selection;
  `layout.free_row_cells_in` and `schematic.preview(cell_in=...)`, both needed so a panel
  outside the row/column grid can preview at its true printed size. Dead module-level
  aliases dropped from `style.py` and `schematic.py`. The one change that travelled the
  other way: `draw_network`'s `node_color` is typed `str | Sequence[str]`, which documents
  behaviour the implementation already had.

## When to stop vendoring and package it

Package figkit when it is stable, judged by a copy-forward that needs **no edits**:

- you copied it into a new paper and did not have to change anything in `figkit/` to build
  that paper's figures, **and**
- nothing got quietly stuck in that paper's own design layer that really belonged in
  figkit (a workaround in `paper_design.py` instead of a fix promoted up is the same
  instability wearing a disguise).

Until then, packaging would force a release cycle for changes that are really just "this
paper needed something new". The 2026-08-28 sync is evidence it is not there yet: that
paper needed two new functions. Note also that vendoring does not decay — frozen papers
never need updates, so copying stays cheap indefinitely. The pressure to package will most
likely come from someone outside wanting to use it, not from this workflow breaking down.
