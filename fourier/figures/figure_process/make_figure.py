"""Draws the diagram of the whole process (METHODOLOGY.md, sections 2 to 8).

    python fourier/figures/figure_process/make_figure.py        writes outputs/process.png and .pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

GREY, GREEN, TEAL = ('#EFEFEF', '#555555', '#1F1F1F'), ('#E4F3EB', '#2F8A63', '#1C6B4A'), ('#DDF0F0', '#007C7C', '#005A5A')     # fill, edge, text
WIDTH, LEFT, RIGHT = 8.6, 0.4, 8.2                      # inches
HEAD, BODY, LINE = 11, 9, 0.205                         # type sizes, and the distance between two lines
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'pdf.fonttype': 42})


class Page:
    """Boxes from the top of the page downwards. `y` is the place of the next one."""

    def __init__(self, height):
        self.fig = plt.figure(figsize=(WIDTH, height))
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, height))
        self.ax.axis('off')
        self.y = height - 0.3

    def box(self, left, right, top, height, title, lines=(), look=GREY, size=HEAD):
        fill, edge, ink = look
        self.ax.add_patch(FancyBboxPatch((left, top - height), right - left, height, boxstyle='round,pad=0,rounding_size=0.1', fc=fill, ec=edge, lw=1))
        self.words((left + right) / 2, top - height / 2 + LINE * len(lines) / 2, title, lines, ink, size)

    def words(self, x, y, title, lines, ink=GREY[2], size=HEAD):
        self.ax.text(x, y, title, ha='center', va='center', fontsize=size, weight='bold', color=ink)
        for i, line in enumerate(lines):
            self.ax.text(x, y - 0.03 - LINE * (i + 1), line, ha='center', va='center', fontsize=BODY, color=ink if ink != GREY[2] else '#444444')

    def arrow(self, words=''):
        x = WIDTH / 2
        self.ax.annotate('', (x, self.y - 0.27), (x, self.y - 0.05), arrowprops=dict(arrowstyle='->', color='#555555', lw=1.3))
        self.ax.text(x + 0.18, self.y - 0.16, words, va='center', fontsize=BODY, color='#444444', style='italic')
        self.y -= 0.32

    def full(self, title, *lines):
        height = 0.36 + LINE * (len(lines) + 0.4)
        self.box(LEFT, RIGHT, self.y, height, title, lines)
        self.y -= height

    def stage(self, title, subtitle, steps):
        """A dashed frame with one row for each step: (what is done, lines, the data and networks used, lines)."""
        heights = [0.42 + LINE * (max(len(step[1]), len(step[3])) + 0.3) for step in steps]
        total = 0.72 + sum(heights) + 0.32 * (len(steps) - 1) + 0.16
        self.ax.add_patch(FancyBboxPatch((LEFT, self.y - total), RIGHT - LEFT, total, boxstyle='round,pad=0,rounding_size=0.15', fc='none', ec='#777777',
                                         lw=1, ls=(0, (4, 3))))
        bottom = self.y - total
        self.words(WIDTH / 2, self.y - 0.22, title, [subtitle], size=HEAD + 0.5)
        self.y -= 0.72
        for i, ((what, lines, used, more), height) in enumerate(zip(steps, heights)):
            if i:
                self.arrow()
            self.box(LEFT + 0.2, 5.3, self.y, height, what, lines)
            self.box(5.45, RIGHT - 0.2, self.y, height, used, more, GREEN)
            self.y -= height
        self.y = bottom


def main():
    page = Page(12.68)
    page.full('Task: learn functions of 5 inputs', 'Three families: smooth (α = 4), less smooth (α = 2) and not smooth (α = 1)',
              'Everything below is done for each family separately')
    page.arrow()
    step, w, h = (RIGHT - LEFT + 0.12) / 4, (RIGHT - LEFT + 0.12) / 4 - 0.12, 0.34
    rows = [['PhyKAN', *(f'Additive {u}' for u in ('sigmoid', 'SiLU', 'ReLU'))],
            ['PhyKAN, 1 hidden', *(f'Additive {u}, 1 hidden' for u in ('sigmoid', 'SiLU', 'ReLU'))],
            ['PhyKAN, 2 hidden', *(f'Additive {u}, 2 hidden' for u in ('sigmoid', 'SiLU', 'ReLU'))],
            [None, *(f'Standard {u}, 1 or 2 hidden' for u in ('sigmoid', 'SiLU', 'ReLU'))]]
    for row in rows:
        for i, name in enumerate(row):
            if name:
                page.box(LEFT + i * step, LEFT + i * step + w, page.y, h, name, look=GREY if i else TEAL, size=8.1)
        page.y -= h + 0.09
    page.ax.text(WIDTH / 2, page.y - 0.09, 'Each PhyKAN with the corner filter or the Q filter; additive and standard networks without, with fixed and with batch normalisation', ha='center',
                 va='center', fontsize=BODY, color='#444444')
    page.ax.text(WIDTH / 2, page.y - 0.09 - LINE, '51 architectures with 61 to 65 parameters: 6 PhyKANs, 27 additive and 18 standard networks', ha='center', va='center', fontsize=BODY, color='#444444')
    page.y -= 0.42
    page.arrow()
    page.stage('Stage 1: pick the architectures, at every budget', '60 functions of the family', [
        ('1. Choose the learning rate', ['Try 6 rates (0.0003 to 0.1), and more while the best is at the edge', 'For each candidate, function and budget'],
         '25 networks per rate', ['train on 1,280 points', 'compare on 320 validation points']),
        ('2. Keep the winners and the local winners of each kind', ['The best at 10,000, and those not significantly different from it', 'Also the best, or tied with it, at any shorter budget'],
         'validation points only', ['the test points are not used'])])
    page.arrow('the architectures are now fixed')
    page.stage('Stage 2: measure, at 500, 1,000, 2,000, 5,000 and 10,000 iterations', '60 new functions of the same family, never used in stage 1', [
        ('3. Choose the learning rate again', ['Only the networks kept in stage 1', 'For each network, function and budget'],
         '25 networks per rate', ['train on 1,280 points', 'compare on 320 validation points']),
        ('4. Train new networks', ['At the chosen rate, for exactly the budget'], '25 new networks', ['new starting weights']),
        ('5. Test, once', ['The result for a function is the median of its 25 networks'], 'test set: 16,384 points', ['not used in any step before'])])
    page.arrow()
    page.full('Figure: test error at each training budget', 'Every kept PhyKAN against every kept additive and standard network: paired test over the 60 functions,',
              "Holm's correction within each budget", 'The longer run, to 20,000 iterations, is only shown and not tested')
    assert 0.1 < page.y < 0.6, page.y
    for ending in ('png', 'pdf'):
        page.fig.savefig(Path(__file__).resolve().parent / 'outputs' / f'process.{ending}', dpi=250, facecolor='white')


if __name__ == '__main__':
    main()
