"""Repeat the selected architecture at the original Adam settings to isolate tuning."""
import json
import torch
from tune2000_train import ROOT, DEFAULT, train
from tune2000_search import REPEAT

if __name__=='__main__':
    name,_,_ = json.loads((ROOT/'selected.json').read_text())
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        train('repeat',name,*DEFAULT,REPEAT)
