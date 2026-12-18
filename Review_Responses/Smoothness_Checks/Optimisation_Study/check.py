"""Recheck archived choices and restore every selected robot model on CPU."""
import numpy as np
import pandas as pd
import torch

from banks import HERE, Banks, GAMMA
from Normalisation_Study.run import Primary
from robot import DATA, KEYS, model, choices
from analyse import compare


@torch.no_grad()
def check_robot(prefix, noise):
    data = pd.read_csv(HERE/f'{prefix}_validation.csv',float_precision='round_trip')
    assert len(data)==(85*6 if prefix=='robot' else 25*8)
    assert not data.duplicated(KEYS+['steps']).any()
    recorded = pd.read_csv(HERE/f'{prefix}_test.csv',float_precision='round_trip')
    if prefix=='robot':
        assert choices(data)[KEYS+['rule','steps']].equals(recorded[KEYS+['rule','steps']])
    else:
        best = data.loc[data.groupby('run').validation.idxmin()]
        expected = recorded[recorded.rule=='selected']
        assert best[KEYS+['steps']].reset_index(drop=True).equals(
            expected[KEYS+['steps']].reset_index(drop=True))
    states = torch.load(HERE/f'{prefix}_states.pt',map_location='cpu',weights_only=True)
    x = torch.tensor(np.load(DATA/f'PreNoise_6a_joint_angles_noise_k={noise}.npy')[15000:])
    y = torch.tensor(np.load(DATA/f'True_6a_effector_locations_noise_k={noise}.npy')[15000:])
    for row in recorded.drop_duplicates(KEYS).itertuples():
        key = tuple(getattr(row,k) for k in KEYS)
        state = states[key]
        net = model(key)
        for parameter, value in zip(net.base.filter_params,state['filters'],strict=True):
            parameter.copy_(value)
        def predict(inputs):
            return net(inputs,state['stats'])[0]*state['sd']+state['centre']
        pred = predict(x)
        torch.testing.assert_close(pred[:1],predict(x[:1]))
        np.testing.assert_allclose((pred-y).square().mean().item(),row.mse,rtol=1e-4)


def check_model():
    for width in (2,4):
        for gamma in (0.,GAMMA):
            net = Banks([5,width,1],(5,10),76000,gamma)
            ref = Primary(600,0,'hidden' if gamma else 'original',f'{width}:5/10')
            x = torch.rand(256,5)
            y = net(x)[0].flatten()
            z = ref(x)[0]
            torch.testing.assert_close(y,z)
            torch.testing.assert_close(torch.autograd.grad(y.square().mean(),tuple(net.parameters())),
                                       torch.autograd.grad(z.square().mean(),tuple(ref.parameters())))


if __name__=='__main__':
    torch.set_num_threads(1)
    check_model()
    check_robot('robot',.1)
    check_robot('transfer',.05)
    compare(exploratory=True)
    compare()
    pv = pd.read_csv(HERE/'pv.csv')
    assert len(pv)==12 and pv.power.between(0,1).all()
    widths = pd.read_csv(HERE/'pv_width.csv')
    assert len(widths)==60 and widths.groupby('width').seed.nunique().eq(5).all()
    checkpoints = pd.read_csv(HERE/'pv_checkpoints.csv')
    assert len(checkpoints)==100
    assert checkpoints.loc[checkpoints.groupby('seed').validation.idxmax()].chosen.all()
    assert checkpoints.test.notna().equals(checkpoints.chosen | checkpoints.episode.eq(2000))
    print('Forward, gradients, choices, restored predictions and control checks passed.')
