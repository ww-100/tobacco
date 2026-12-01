import numpy as np


def quality_reward(prediction, bounds):
    y = np.asarray(prediction)
    lo, hi = bounds[:, 0], bounds[:, 1]
    if y.shape != lo.shape or not np.isfinite(y).all():
        raise ValueError('Invalid quality prediction')
    return -float(np.mean(np.maximum(np.maximum(lo - y, y - hi), 0) / (hi - lo)))
