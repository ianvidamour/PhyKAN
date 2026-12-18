"""Fresh functions for the preselected width contrast and fixed gain calibration."""
from experiment import sweep, torch, MLPS

if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        # Keep the two-node intervention fixed before viewing these seeds.
        sweep('confirm', ('10/20', '2:5/10')+MLPS, kinds=('add','0.25:0','0.25:2'),
              seeds=range(400,420), levels=(0.,.2))
        sweep('calibrate', ('12/10',), kinds=('add',), seeds=range(400,420),
              levels=(0.,.2), variants=((1,0),(2,0),(4,0)))
        sweep('wide_scale', ('2:5/10',), kinds=('0.25:0','0.25:2'), seeds=range(400,420),
              levels=(0.,.2), variants=((2,0),))
