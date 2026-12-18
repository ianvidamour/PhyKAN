"""Exploratory scale comparisons on the same confirmation draws."""
from experiment import sweep, torch

if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        sweep('extra_gain', ('2:5/10',), kinds=('0.25:0','0.25:2'), seeds=range(400,420),
              levels=(0.,.2), variants=((4,0),))
        sweep('extra_learn', ('12/10',), kinds=('add',), seeds=range(400,420),
              levels=(0.,.2), variants=(('learn',0),))
