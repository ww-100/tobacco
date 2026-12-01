import numpy as np


class ActionAdapter:
    dimension = 13

    def __init__(self, schema):
        self.schema = schema

    def mask(self, stage):
        return np.arange(13) < len(self.schema.actions[stage])

    def decode(self, stage, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape != (13,) or not np.isfinite(a).all() or (np.abs(a) > 1).any():
            raise ValueError('Expected finite 13D action within [-1,1]')
        lo, hi = self.schema.low[stage], self.schema.high[stage]
        return lo + (a[:len(lo)] + 1) * .5 * (hi - lo)

    def encode(self, stage, physical):
        lo, hi = self.schema.low[stage], self.schema.high[stage]
        a = np.zeros(13, np.float32)
        a[:len(lo)] = np.clip(2 * (np.asarray(physical) - lo) / (hi - lo) - 1, -1, 1)
        return a
