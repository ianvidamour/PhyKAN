"""Fixed robotics transfer menu at k=0.05, chosen before new training."""
import pandas as pd
import torch

from banks import GAMMA, HERE
from robot import inputs, fit_group, RUNS, STEPS, select, evaluate


def train():
    splits, test = inputs(.05)
    frames, states = [], {}
    for width, depth in [(4,1),(8,2),(12,2)]:
        for gamma in ((0.,GAMMA) if depth==2 else (0.,)):
            print(width, depth, gamma, flush=True)
            keys = [(r,width,depth,gamma,1.,.01) for r in RUNS]
            frames.append(fit_group(keys,splits,states,STEPS+(6000,8000)))
    df = pd.concat(frames,ignore_index=True)
    df.to_csv(HERE/'transfer_validation.csv',index=False)
    groups = {'baseline':df[df.width==4], 'raw8':df[(df.width==8)&(df.gamma==0)],
              'raw12':df[(df.width==12)&(df.gamma==0)],
              'normalised12':df[(df.width==12)&(df.gamma>0)], 'selected':df}
    choices = pd.concat([select(frame).assign(rule=name) for name,frame in groups.items()])
    torch.save(states,HERE/'transfer_states.pt')
    evaluate(choices,states,splits,test,.05,'transfer_test.csv')


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        train()
