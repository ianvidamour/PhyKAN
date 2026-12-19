"""figkit: reusable, science-free framework for research figures.

Importing figkit first runs ``bootstrap`` so MPLCONFIGDIR is set before any
submodule imports Matplotlib. Submodules (config, layout, legos, modload,
palettes, plotting, schematic, style) are imported explicitly by each figure.

See specs/CODE_SPECIFICATION.md.
"""

from __future__ import annotations

from . import bootstrap  # noqa: F401  (sets MPLCONFIGDIR before Matplotlib imports)
