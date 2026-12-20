"""Complete the paired constant-versus-decaying comparison when constant wins."""
import json
import torch
from mlp1998_train import ROOT, DEFAULT, REPEAT, train

if __name__=='__main__':
    name,initial,decay = json.loads((ROOT/'selected.json').read_text())
    torch.set_num_threads(1)
    if (initial,decay)==DEFAULT:
        with torch.cuda.stream(torch.cuda.Stream()):
            train('repeat',name,initial,.99,REPEAT)
