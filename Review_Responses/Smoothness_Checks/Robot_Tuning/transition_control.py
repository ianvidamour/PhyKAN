"""Generate matched abrupt controls using the same blend implementation as the ramp."""
import torch
from transition_train import train, WIDTHS, LEVELS

if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for width in WIDTHS:
            for noise in LEVELS:
                train(width,noise,'abrupt')
