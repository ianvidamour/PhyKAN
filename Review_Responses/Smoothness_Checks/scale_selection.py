"""Select an output multiplier using validation MSE and output saturation only."""
import numpy as np
import pandas as pd


def choose_scale(checkpoints, require_lower_saturation=True):
    """Return scale and step for one task, split and start. Retain x1 on ties.

    Supply one row per scale and checkpoint. Saturation is the fraction of
    output parameters with transformed values below .01 or above .99.
    Set require_lower_saturation=False to minimise validation MSE alone.
    The caller retains the corresponding weights and scales at inference.
    """
    scores = checkpoints[['scale', 'steps', 'validation', 'saturation']].copy()
    scores['scale'] = pd.to_numeric(scores.scale)
    if (not np.isfinite(scores.to_numpy()).all() or
            not scores.saturation.between(0, 1).all() or (scores.validation < 0).any() or
            scores.duplicated(['scale', 'steps']).any() or (scores.scale <= 0).any() or
            not scores.scale.eq(1).any()):
        raise ValueError('Expected valid, unique checkpoints including scale 1.')
    scores = scores.sort_values(['validation', 'scale', 'steps'])
    best = scores.drop_duplicates('scale')
    original = best[best.scale == 1].iloc[0]
    eligible = best[(best.saturation < original.saturation) &
                    (best.validation < original.validation)]
    if not require_lower_saturation:
        eligible = best[best.validation < original.validation]
    chosen = original if eligible.empty else eligible.iloc[0]
    return float(chosen.scale), int(chosen.steps)
