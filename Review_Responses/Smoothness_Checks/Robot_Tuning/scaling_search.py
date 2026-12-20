"""Match the earlier coordinate search and reserve runs 6–9 for comparison."""
import json
import sys
import numpy as np
import pandas as pd
import torch
from scaling_train import ROOT, LAYOUTS, DEFAULT, SCREEN, CONFIRM, REPEAT, STEPS, train


def search(budget,family):
    folder = ROOT/f'{budget}_{family}'
    base = (0,*DEFAULT[family])
    scores = {}

    def evaluate(stage,key,cases,results):
        data = train(budget,family,stage,key,cases)
        final = data[data.steps==STEPS]
        assert list(zip(final.noise,final.run))==cases
        results[key] = float(np.exp(np.log(final.validation).mean()))
        rows = [dict(layout=n,initial=i,decay=g,validation=v) for (n,i,g),v in results.items()]
        pd.DataFrame(rows).sort_values('validation').to_csv(folder/f'{stage}_rank.csv',index=False)

    def trial(key):
        if key not in scores and len(scores)<13:
            evaluate('screen',key,SCREEN,scores)

    for i in range(5):
        trial((i,*DEFAULT[family]))
    first,second = sorted(scores,key=scores.get)[:2]
    layout = first[0]
    rates = (.005,.02) if family=='phykan' else (.0005,.003)
    gammas = (.98,.97,.995) if family=='phykan' else (.99,.97,.95)
    for initial in rates:
        trial((layout,initial,first[2]))
    initial = min(scores,key=scores.get)[1]
    for gamma in gammas:
        trial((layout,initial,gamma))
    _,initial,decay = min(scores,key=scores.get)
    for scale in ((.7,1.4) if family=='phykan' else (.6,1.6)):
        trial((layout,round(initial*scale,7),decay))
    _,initial,decay = min(scores,key=scores.get)
    trial((second[0],initial,decay))
    trial((second[0],initial,gammas[1]))
    assert len(scores)==13
    finalists = list(dict.fromkeys([*sorted(scores,key=scores.get)[:2],base]))
    if len(finalists)<3:
        finalists.append(sorted(scores,key=scores.get)[2])
    confirm = {}
    for key in finalists:
        evaluate('confirm',key,CONFIRM,confirm)
    winner = min(confirm,key=confirm.get)
    (folder/'selected.json').write_text(json.dumps(winner))
    print(folder.name,'locked',winner,flush=True)
    repeats = list(dict.fromkeys([winner,base,(winner[0],*DEFAULT[family]),*sorted(confirm,key=confirm.get)]))
    for key in repeats[:3]:
        train(budget,family,'repeat',key,REPEAT)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for b in LAYOUTS:
            for family in ('phykan','mlp'):
                if len(sys.argv)==1 or f'{b}_{family}' in sys.argv[1:]:
                    search(b,family)
