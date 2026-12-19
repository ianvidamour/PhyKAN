"""Reusable colour inventory and named palette options.

Colours are named by hue. Projects select a palette and assign scientific meaning
in their own design layer; FigKit carries no method- or paper-specific identities.
"""

from __future__ import annotations


COLORS = {
    "teal": "#007A7A",
    "warm_orange": "#D95F45",
    "ochre": "#A36F18",
    "dark_slate": "#30343B",
    "soft_taupe": "#7B6B59",
    "ink_plum": "#504759",
    "blue_black": "#20242A",
    "medium_gray": "#737373",
    "light_blue_gray": "#D8DEE6",
    "black": "#111111",
    "warm_ivory": "#F3EFE8",
    "light_gray": "#C9C9C9",
    "near_black": "#050A12",
    "white": "#FFFFFF",
    "muted_blue_gray": "#7A828C",
}


# Descriptive palette names only. A project maps these hues to methods, signals,
# annotations, or any other domain meaning in its own central palette module.
PALETTES = {
    "teal_orange_slate": {
        key: COLORS[key]
        for key in (
            "teal", "warm_orange", "dark_slate", "blue_black",
            "warm_ivory", "light_blue_gray", "medium_gray",
        )
    },
    "teal_ochre_plum": {
        key: COLORS[key]
        for key in (
            "teal", "ochre", "ink_plum", "blue_black",
            "warm_ivory", "light_blue_gray", "medium_gray",
        )
    },
    "teal_taupe_blue_black": {
        key: COLORS[key]
        for key in (
            "teal", "soft_taupe", "blue_black", "dark_slate",
            "warm_ivory", "light_blue_gray", "medium_gray",
        )
    },
}
