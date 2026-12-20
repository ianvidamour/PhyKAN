"""Follow the PhyKAN screen, validation and repeat design with MLP-specific rates."""
import json
import torch
import numpy as np
import pandas as pd
from mlp1998_train import ROOT, LAYOUTS, DEFAULT, SCREEN, CONFIRM, REPEAT, BASE, STEPS, train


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
    for initial in (.0005,.003):
        trial(name,initial,1.)
    initial = min(scores,key=scores.get)[1]
    for decay in (.99,.97,.95):
        trial(name,initial,decay)
    _,initial,decay = min(scores,key=scores.get)
    for scale in (.6,1.6):
        trial(name,round(initial*scale,7),decay)
    _,initial,decay = min(scores,key=scores.get)
    trial(second[0],initial,decay)
    if len(scores)<13:
        trial(second[0],.001,.97)
    finalists = list(dict.fromkeys([*sorted(scores,key=scores.get)[:2],BASE]))
    if len(finalists)<3:
        finalists.append(sorted(scores,key=scores.get)[2])
    confirm = {}
    for key in finalists:
        confirm[key] = evaluate('confirm',key,CONFIRM)
        record('confirm',confirm)
    winner = min(confirm,key=confirm.get)
    (ROOT/'selected.json').write_text(json.dumps(winner))
    print('Locked configuration',winner,flush=True)
    for key in dict.fromkeys((BASE,winner,(winner[0],*DEFAULT))):
        evaluate('repeat',key,REPEAT)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        search()
