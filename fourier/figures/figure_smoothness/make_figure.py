#!/usr/bin/env python3
"""Draws the figure from the tables in extracted_data/. It trains and computes nothing else.

    python fourier/figures/figure_smoothness/make_figure.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / 'common/figkit')]   # the study's design; figkit: the copy shared by the repository

import numpy as np
import matplotlib.pyplot as plt
from figkit import layout, plotting, schematic, style
from matplotlib.patches import Circle, FancyBboxPatch

import phykan_design as design

CONFIG = design.load_config(HERE)
DATA = CONFIG['data']

# category in the tables: colour, line and marker. The order is the order of the legend.
SIGMOID, SILU, RELU = dict(ls='-', marker='o'), dict(ls=(0, (3, 1.5)), marker='s'), dict(ls=(0, (1, 1.3)), marker='^')
DEEPER, DEEPEST = ', 1 hidden layer', ', 2 hidden layers'      # open markers; a diamond for 2 hidden layers
UNITS = {'sigmoid': SIGMOID, 'SiLU': SILU, 'ReLU': RELU}
TWO = dict(marker='D')
SHOWN = {}
for phykan in ('PhyKAN', 'PhyKAN Q'):
    SHOWN |= {phykan: dict(color=design.TEAL, **SIGMOID), phykan + DEEPER: dict(color=design.TEAL, **SIGMOID),
              phykan + DEEPEST: dict(color=design.TEAL, **{**SIGMOID, **TWO})}
for deeper in ('', DEEPER, DEEPEST):
    SHOWN |= {f'Additive, {unit}{deeper}': dict(color=design.TAUPE, **{**look, **(TWO if deeper == DEEPEST else {})}) for unit, look in UNITS.items()}
SHOWN |= {f'Network, {unit}': dict(color=design.SLATE, **look) for unit, look in UNITS.items()}
SHOWN |= {f'Network, {unit}{DEEPEST}': dict(color=design.SLATE, **{**look, **TWO}) for unit, look in UNITS.items()}

CHOSEN_AT = 10_000                                   # the budget at which the networks were chosen; the longer run is only shown
FAMILIES = {4: 'Smooth', 2: 'Less smooth', 1: 'Not smooth'}                  # alpha: wave k has strength 1 / k^alpha
PHYKAN = 'phykan_q_5d_0_f4_gain30_bias'                                       # the PhyKAN winner in all three families


# ---- Data -----------------------------------------------------------------------------------------------------------------------

def read_table(name):
    with open(HERE / 'extracted_data' / name) as f:
        return list(csv.DictReader((line for line in f if not line.startswith('#')), delimiter='\t'))


def read_errors():
    """{(alpha, architecture): {budget: one test error for each member}}"""
    errors = defaultdict(lambda: defaultdict(list))
    for row in read_table('errors.tsv'):
        errors[int(row['alpha']), row['architecture']][int(row['budget'])].append(float(row['error']))
    return errors


# ---- a: the networks that compete -------------------------------------------------------------------------------------------------------

def edge_box(ax, x, y, w, h, v, color):
    """A small box with the curve that one connection has learned, scaled to the box."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.022', facecolor='white',
                                edgecolor=schematic.INK, lw=style.SCHEMATIC_STYLE['box_lw'], zorder=3))
    t = np.linspace(-1, 1, len(v))
    v = (v - v.min()) / np.ptp(v) - 0.5
    ax.plot(x + t * w * 0.38, y + v * h * 0.62, color=color, lw=style.SCHEMATIC_STYLE['curve_lw'], solid_capstyle='round', zorder=4)


def node(ax, x, y, r, color):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=schematic.INK, lw=style.SCHEMATIC_STYLE['node_lw'], zorder=5))


def link(ax, *ends):
    schematic.connect(ax, *ends, alpha=0.8)


def heading(ax, x, text):
    """A title on the same line as the titles of the panels beside it."""
    ax.annotate(text, (x, 1), xycoords=('data', 'axes fraction'), xytext=(0, 4), textcoords='offset points', ha='center',
                va='baseline', fontsize=style.DEFAULT_MPL_STYLE['axes.titlesize'], weight='semibold', annotation_clip=False)


def structures(ax):
    """One unit is one inch, so circles are round and sizes are those on paper."""
    W, H = design.GRID['row_span_in'], design.SQUARE_IN
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis('off')
    size = style.SCHEMATIC_STYLE
    rows = np.linspace(H - 0.10, 0.34, 5)
    middle = rows.mean()
    r, w, h = 0.045, 0.26, 0.125
    u = np.linspace(-1, 1, 60)
    filter_shape, unit_shape = 1 / np.sqrt((1 + 10 ** (3.2 * u)) * (1 + 10 ** (-3.2 * u))), 1 / (1 + np.exp(-5 * u))

    def output(x):
        node(ax, x, middle, 0.06, 'white')
        schematic.text(ax, x, middle, '+', style.SCHEMATIC_STYLE['title_size'], weight='semibold')

    def describe(x, name, *words):
        heading(ax, x, name)
        for line, y in zip(words, (0.115, 0.015)):
            schematic.text(ax, x, y, line, size['box_text_size'], color=design.MUTED)

    def network(x, middle_of_text, name, color, shape, words, hidden=False):
        for y in rows:
            node(ax, x, y, r, color)
            link(ax, x + r, y, x + 0.12, y)
            edge_box(ax, x + 0.12 + w / 2, y, w, h, shape, color)
            link(ax, x + 0.12 + w, y, x + 0.60 - 0.055, middle)
        if hidden:                                          # the sum goes into one sigmoid neuron, and more units follow
            node(ax, x + 0.60, middle, 0.06, color)
            link(ax, x + 0.66, middle, x + 0.72, middle)
            edge_box(ax, x + 0.72 + w / 2, middle, w, h, shape, color)
            link(ax, x + 0.72 + w, middle, x + 1.10 - 0.055, middle)
        output(x + (1.10 if hidden else 0.60))
        describe(middle_of_text, name, words, '61 parameters')

    network(0.00, 0.31, 'PhyKAN', design.TEAL, filter_shape, '4 filters per input, corner or Q filter')
    network(1.05, 1.62, 'PhyKAN, 1 or 2 hidden', design.TEAL, filter_shape, '3 per input, then 5; or 2, then 3', hidden=True)
    network(2.60, 2.91, 'Additive', design.TAUPE, unit_shape, '3 or 4 units per input')
    network(3.65, 4.22, 'Additive, 1 or 2 hidden', design.TAUPE, unit_shape, '2 or 3 per input, then 5; or 2, then 3', hidden=True)
    x, hidden = 5.25, np.linspace(H - 0.08, 0.32, 9)        # every input goes into every unit
    for y in rows:
        for unit in hidden:
            ax.plot([x, x + 0.42], [y, unit], color=schematic.INK, lw=style.SCHEMATIC_STYLE['network_lw'], alpha=0.45, zorder=1)
        node(ax, x, y, r, design.SLATE)
    for unit in hidden:
        ax.plot([x + 0.42, x + 0.84], [unit, middle], color=schematic.INK, lw=style.SCHEMATIC_STYLE['network_lw'], alpha=0.45, zorder=1)
        node(ax, x + 0.42, unit, 0.034, design.SLATE)
    output(x + 0.84)
    describe(x + 0.42, 'Standard network', '8 or 9 units; or 6, then 2 or 3', '61 to 65 parameters')
    for part in ax.get_children():
        part.set_clip_on(False)


# ---- e: the gain grows with smoothness --------------------------------------------------------------------------------------------

def gain_panel(ax):
    """Error of the best additive and of the best standard network divided by that of the PhyKAN, at 10,000 iterations, for each family.
    The best network of a kind is its winner on validation (winners.tsv); the ratio is the geometric mean over the 60 test functions of the
    ratio on each function, with its 95% bootstrap interval (tests.tsv)."""
    best = {(int(row['alpha']), row['category'].split(',')[0]): row['architecture']
            for row in read_table('winners.tsv') if row['role'] == 'winner'}
    rows = {(int(row['alpha']), row['architecture']): row for row in read_table('tests.tsv')
            if row['phykan'] == PHYKAN and int(row['budget']) == CHOSEN_AT}
    alphas = sorted(FAMILIES)
    for kind, label, color, filled in (('Additive', 'Best additive', design.TAUPE, True),
                                       ('Network', 'Best standard', design.SLATE, False)):
        found = [rows[alpha, best[alpha, kind]] for alpha in alphas]
        ratio, low, high = (np.array([float(row[key]) for row in found]) for key in ('error_divided_by_phykan', 'low95', 'high95'))
        ax.errorbar(alphas, ratio, yerr=[ratio - low, high - ratio], color=color, marker='o', **design.MARKER,
                    mfc=color if filled else 'white', lw=style.PLOT_STYLE['band_lw'], capsize=design.CAP_SIZE,
                    elinewidth=style.PLOT_STYLE['reference_lw'], label=label, zorder=4)
    plotting.style_log_axes(ax, xlabel='Smoothness α', ylabel='Error ÷ PhyKAN error', title='Gain of the PhyKAN', log_y=True)
    ax.set_xscale('log', base=2)
    ax.set_xticks(alphas, [f'{a}' for a in alphas])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(0.8, 5)
    ax.set_ylim(0.7, 200)
    ax.set_yticks([1, 10, 100], ['1', '10', '100'])
    ax.yaxis.set_minor_formatter('')
    ax.legend(**{**style.LEGEND, 'loc': 'upper left'})
    ax.yaxis.tick_right()                                   # its y axis on the outer edge, where the margin holds the label
    ax.yaxis.set_label_position('right')
    ax.spines['right'].set_visible(True)
    ax.spines['left'].set_visible(False)


# ---- c, d, e: what is learned -------------------------------------------------------------------------------------------------------

def function_panel(ax, alpha, first):
    """The part of one function that depends on each of its five inputs."""
    table = [row for row in read_table('functions.tsv') if int(row['alpha']) == alpha]
    shades = [1.0, 0.8, 0.62, 0.46, 0.32]
    for i, shade in enumerate(shades):
        part = [row for row in table if int(row['input']) == i + 1]
        ax.plot([float(row['x']) for row in part], [float(row['y']) for row in part], color=design.PLUM, alpha=shade,
                lw=style.PLOT_STYLE['continuous_trace_lw'], solid_capstyle='round')
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
    ax.set_title(f'{FAMILIES[alpha]} (α = {alpha})', pad=4, weight='semibold')
    ax.set_xlabel('Input')
    if first:
        ax.set_ylabel('Contribution')
    tidy(ax)


# ---- f, g, h: how well it is learned ------------------------------------------------------------------------------------------------

def error_panel(ax, errors, alpha, first):
    """One line for each network of winners.tsv that has stage-two runs. Open markers: 1 hidden layer. Thin lines: kept but not the winner (tied
    with it at 10,000, or the best or tied at a shorter budget). Pale, on the right: the longer run."""
    chosen = [row for row in read_table('winners.tsv') if int(row['alpha']) == alpha and (alpha, row['architecture']) in errors]
    for row in chosen:
        name, by_budget = row['category'], errors[alpha, row['architecture']]
        look, deeper, tied = SHOWN[name], 'hidden' in name or name.startswith('Network'), row['role'] != 'winner'
        budgets = sorted(by_budget)
        centre, low, high = np.array([np.percentile(by_budget[b], (50, 25, 75)) for b in budgets]).T
        face = 'white' if deeper else look['color']
        top = 6 if name.startswith('PhyKAN') else 4
        main = [b <= CHOSEN_AT for b in budgets].index(False)                       # the last point is the longer run
        size = design.KEPT if tied else dict(lw=style.PLOT_STYLE['band_lw'], **design.MARKER)
        ax.plot(budgets[main - 1:], centre[main - 1:], color=look['color'], marker=look['marker'], mfc=face, alpha=0.45, zorder=3, **size)
        if tied:
            ax.plot(budgets[:main], centre[:main], color=look['color'], marker=look['marker'], mfc=face, zorder=top, label='_', **size)
        else:
            plotting.draw_band(ax, budgets[:main], centre[:main], low[:main], high[:main], color=look['color'], label=name, marker=look['marker'])
            ax.lines[-1].set(markerfacecolor=face, zorder=top)
    ax.axvline(CHOSEN_AT * 2 ** 0.5, **design.REFERENCE, zorder=1)
    plotting.style_log_axes(ax, xlabel='Training budget (iterations)', ylabel='Test error' if first else '',
                            title=f'{FAMILIES[alpha]} functions', log_y=True)
    ax.set_xticks(budgets, ['500', '1k', '2k', '5k', '10k', '20k'])
    ax.xaxis.set_minor_formatter('')



def mark_significant(ax, errors, alpha):
    """The winner gets the star. A teal star below a kept PhyKAN that is significantly better than every kept network that is not a PhyKAN. A brown
    star below the lowest network that is significantly better than every kept PhyKAN."""
    tests = defaultdict(lambda: defaultdict(list))                 # budget: phykan: (row, ratio, significant)
    for row in read_table('tests.tsv'):
        if int(row['alpha']) == alpha:
            tests[int(row['budget'])][row['phykan']].append((row, float(row['error_divided_by_phykan']), float(row['p_holm']) < 0.05))
    for budget, by_phykan in tests.items():
        best = [phykan for phykan, rows in by_phykan.items() if all(significant and ratio > 1 for _, ratio, significant in rows)]
        ahead = {row['architecture'] for row, _, _ in next(iter(by_phykan.values()))}
        for rows in by_phykan.values():                             # better than every kept PhyKAN
            ahead &= {row['architecture'] for row, ratio, significant in rows if significant and ratio < 1}
        assert all(name.startswith('additive') for name in ahead), 'the brown star stands for an additive network'
        if best:
            y, color = min(np.median(errors[alpha, phykan][budget]) for phykan in best), design.TEAL
        elif ahead:
            y, color = min(np.median(errors[alpha, name][budget]) for name in ahead), design.TAUPE
        else:
            continue
        ax.annotate('*', (budget, y), xytext=(0, -0.9 * design.STAR_SIZE), textcoords='offset points', ha='center', va='center', fontsize=design.STAR_SIZE, weight='bold',
                    color=color, zorder=7)


def tidy(ax):
    look = style.PLOT_STYLE
    ax.grid(True, axis='y', color=look['grid_color'], lw=look['grid_lw'], alpha=look['grid_alpha'])
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(colors=look['tick_color'], pad=look['tick_pad'])


def share_limits(axes):
    """The same y axis, just large enough for the data of both, so that two panels can be compared."""
    low, high = zip(*(ax.get_ylim() for ax in axes))
    for ax in axes:
        ax.set_ylim(min(low), max(high))


# ---- The figure ------------------------------------------------------------------------------------------------------------------

def key(ax):
    """What the lines, markers and stars of f-h mean, in the slot beside them."""
    from matplotlib.lines import Line2D
    ax.axis('off')
    line = lambda color, **look: Line2D([], [], **{'color': color, 'lw': style.PLOT_STYLE['band_lw'], **design.MARKER, **look})
    entries = [(line(design.TEAL, marker='o'), 'PhyKAN Q'), (line(design.TAUPE, marker='o'), 'Additive'),
               (line(design.SLATE, marker='o', mfc='white'), 'Standard'),
               (line(design.MUTED, marker='o', ls=''), 'no hidden layer'), (line(design.MUTED, marker='o', mfc='white', ls=''), '1 hidden layer'),
               (line(design.MUTED, marker='D', mfc='white', ls=''), '2 hidden layers'),
               (Line2D([], [], color=design.MUTED, **design.KEPT), 'kept, not the winner'),
               (Line2D([], [], color=design.TEAL, marker='$*$', ls='', markersize=design.STAR_SIZE * 0.6), 'PhyKAN better than all')]
    ax.legend(*zip(*entries), **{**style.LEGEND, 'loc': 'center left', 'borderaxespad': 0})


def main():
    style.apply_matplotlib_style()
    row = design.SHAPES['four_squares']
    lay = dict(CONFIG['layout'], row_heights_in=[row.height_in] * 3, row_heights_in_reason='every row as high as the square cells')
    fig = layout.new_figure({**CONFIG, 'layout': lay})
    gs = layout.grid(fig, lay)
    a = fig.add_subplot(gs[0, :])
    structures(a)
    rows = [layout.free_row_axes(fig, gs[r, :], row, reason='four square cells') for r in (1, 2)]
    examples, results = rows[0][:3], rows[1][:3]
    errors = read_errors()
    for i, alpha in enumerate(FAMILIES):
        function_panel(examples[i], alpha, i == 0)
        error_panel(results[i], errors, alpha, i == 0)
        mark_significant(results[i], errors, alpha)
    share_limits(examples)
    for ax in results:
        ax.set_ylim(1e-5, 1)                                # the variance of the functions: the error of a network that learned nothing
    gain_panel(rows[0][3])
    key(rows[1][3])

    layout.place_panel_letters(fig, dict(zip('abcdefgh', [a, *examples, rows[0][3], *results])))
    design.check(fig)
    for ending in ('png', 'pdf'):
        fig.savefig(HERE / 'outputs' / f'figure_smoothness.{ending}', facecolor='white')


if __name__ == '__main__':
    main()
