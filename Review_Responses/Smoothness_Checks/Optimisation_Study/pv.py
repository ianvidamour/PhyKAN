"""Apply the repository's PV simulator to fresh common draws for saved actors."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]/'PV_equal_penalty'/'PV_Seed_Diagnostics'
sys.path.insert(0,str(ARCHIVE))
from probe import common_draws, initial_states, rollout, make_kan, WIDTH, FILTERS, PV_DIR


def score(actor, power, current, seed, size):
    curve, voltage = common_draws(power, seed, size)
    states = initial_states(power, current, curve, voltage)
    _, _, values, _, boundary = rollout(actor, states, power, current, curve,
                                        clip_voltage=False, steps=50)
    return values.mean(), boundary.mean()


if __name__ == '__main__':
    torch.set_num_threads(1)
    power = np.load(PV_DIR/'power_data.npy')
    current = np.load(PV_DIR/'current_data.npy')
    data = pd.read_csv(ARCHIVE/'checkpoint_probes.csv')
    rows = []
    for seed in (3,4,5):
        for condition, lr in [('baseline',.01),('lower_critic_lr',.003)]:
            trials = data[(data.condition==condition)&(data.seed==seed)&
                          (data.episode>=250)&(data.episode%50==0)].sort_values('episode')
            assert trials.episode.tolist()==list(range(250,2001,50))
            for rule, index in [('endpoint',trials.index[-1]),('validation',trials.power_fraction.idxmax())]:
                chosen = trials.loc[index]
                path = ARCHIVE/'runs'/condition/f'seed_{seed}'/'snapshots'/f'{chosen.episode}.pt'
                actor = make_kan([WIDTH], FILTERS, .001, lr, PV_DIR)[0]
                actor.filter_params[:] = torch.load(path, map_location='cpu',weights_only=True)[0]
                replay, _ = score(actor,power,current,41000,256)
                np.testing.assert_allclose(replay,chosen.power_fraction,atol=1e-7)
                fresh, boundary = score(actor,power,current,202702,1024)
                rows.append(dict(seed=seed,critic_lr=lr,rule=rule,episode=chosen.episode,
                                 validation=replay,power=fresh,boundary=boundary))
    pd.DataFrame(rows).to_csv(HERE/'pv.csv',index=False)
