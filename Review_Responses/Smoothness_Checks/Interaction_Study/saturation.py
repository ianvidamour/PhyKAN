"""Fixed scaling, projected Adam and a one-parameter output calibration."""
from experiment import sweep, torch

if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        sweep('saturation', ('12/10','10/20','2:5/10'), kinds=('add','0.1:2'),
              levels=(0.,.2), variants=((1,0),(2,0),(4,0),(1,2),('learn',0)))
