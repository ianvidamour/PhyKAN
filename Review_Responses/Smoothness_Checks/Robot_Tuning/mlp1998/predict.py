"""CPU inference for the selected dense ReLU networks."""
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent


def build(shape):
    layers = []
    for i,(a,b) in enumerate(zip(shape,shape[1:])):
        if i:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a,b))
    model = nn.Sequential(*layers)
    assert sum(p.numel() for p in model.parameters())==1998
    return model


def load_model(noise):
    state = torch.load(ROOT/f'model_{float(noise)}.pt',weights_only=True,map_location='cpu')
    assert state['noise']==noise
    model = build(state['shape'])
    model.load_state_dict(state['state_dict'])
    return model.eval()


@torch.no_grad()
def predict(x,noise=.05):
    """Return unscaled XYZ for a single six-value input or a batch of rows."""
    x = torch.as_tensor(x,dtype=torch.float32,device='cpu')
    if x.ndim==1:
        x = x[None]
    if x.ndim!=2 or x.shape[1]!=6:
        raise ValueError('Expected six columns of pre-noise joint inputs.')
    return load_model(noise)(x)
