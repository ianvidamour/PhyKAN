"""Dimension and filter-budget checks using common clean interaction targets."""
from experiment import sweep, torch

if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        # Pair widths 1/2 at 210 weights and at 10/5 input filters per edge.
        for d, names in [(2,('18/34','2:9/17')), (8,('6/22','2:3/11'))]:
            sweep(f'dim{d}', names+('10/20','2:5/10'), dim=d, kinds=('add','0.25:0'))
        # In 5D, double the filter budget to permit wider models at 5+ filters per input.
        sweep('double', ('20/40','2:10/20','4:5/10','5:4/8'),
              kinds=('add','0.25:0','0.25:2'))
