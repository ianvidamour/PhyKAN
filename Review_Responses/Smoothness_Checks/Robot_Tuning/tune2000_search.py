"""Coordinate search, cross-noise validation and locked repeat on remaining runs."""
import json
import torch
import numpy as np
import pandas as pd
from tune2000_train import ROOT, LAYOUTS, DEFAULT, SCREEN, CONFIRM, STEPS, train

REPEAT = [(k,r) for k in (.01,.05,.1) for r in range(6,10)]
BASE = ('reference',*DEFAULT)


def evaluate(stage,config,cases):
    data = train(stage,*config,cases)
    final = data[data.steps==STEPS]
    assert list(zip(final.noise,final.run))==cases
    return float(np.exp(np.log(final.validation).mean()))


def record(stage,scores):
    rows = [dict(name=n,initial=i,decay=g,validation=v) for (n,i,g),v in scores.items()]
    pd.DataFrame(rows).sort_values('validation').to_csv(ROOT/f'{stage}_rank.csv',index=False)


def search():
    scores = {}
    def trial(name,initial,decay):
        key = (name,initial,decay)
        if key not in scores:
            scores[key] = evaluate('screen',key,SCREEN)
            record('screen',scores)
    for name in LAYOUTS:
        trial(name,*DEFAULT)
    first,second = sorted(scores,key=scores.get)[:2]
    name = first[0]
    for initial in (.005,.02):
        trial(name,initial,.99)
    initial = min(scores,key=scores.get)[1]
    for decay in (.98,.97,.995):
        trial(name,initial,decay)
    _,initial,decay = min(scores,key=scores.get)
    for scale in (.7,1.4):
        trial(name,round(initial*scale,6),decay)
    _,initial,decay = min(scores,key=scores.get)
    trial(second[0],initial,decay)
    finalists = list(dict.fromkeys([*sorted(scores,key=scores.get)[:2],BASE]))
    confirm = {}
    for key in finalists:
        confirm[key] = evaluate('confirm',key,CONFIRM)
        record('confirm',confirm)
    winner = min(confirm,key=confirm.get)
    (ROOT/'selected.json').write_text(json.dumps(winner))
    print('Locked configuration',winner,flush=True)
    for key in dict.fromkeys((BASE,winner)):
        evaluate('repeat',key,REPEAT)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        search()
