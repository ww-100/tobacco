import copy
import numpy as np
from .action_adapter import ActionAdapter
from .config import STAGES, LABEL
from .reward import quality_reward
from .availability import require_decision_proxy


class TobaccoEnv:
    observation_dim, action_dim = 197, 13

    def __init__(self, proxy, seed=42, *, historical_diagnostic=False):
        self.proxy, self.schema = proxy, proxy.schema
        self.adapter = ActionAdapter(self.schema)
        self.rng = np.random.default_rng(seed)
        self.stage = 5
        self.historical_diagnostic = historical_diagnostic

    def reset(self, seed=None, *, position=None):
        if not self.historical_diagnostic:
            require_decision_proxy(self.proxy)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        pos = int(self.rng.integers(len(self.proxy.data.episodes))) if position is None else position
        item = self.proxy.data.episode(pos, self.schema)
        self.sample_id = item.sample_id
        self.raw = item.raw.copy()
        self.reference = item.reference.copy()
        self.measurements = copy.deepcopy(item.actual_measurements)
        for c, value in self.measurements.items():
            if not np.isclose(self.reference[self.schema.process_cols.index(c)], value):
                raise ValueError('Actual measurement source mismatch')
        self.process = self.reference.copy()
        self.history, self.records = [], []
        self.stage = 0
        return self._observation(), self.metadata()

    def metadata(self):
        return dict(sample_id=self.sample_id, label=LABEL, future_information_leakage=True,
                    actual_measurements=self.measurements.copy(),
                    measurement_source='current historical batch; unavailable at decision time',
                    reference_source='current training batch plan explicitly fixed at reset')

    def _observation(self):
        s, p = self.schema, self.proxy
        onehot = np.zeros(5)
        if self.stage < 5:
            onehot[self.stage] = 1
        executed, quality, done = np.zeros(40), np.zeros(33), np.zeros(5)
        for k, y in enumerate(self.history):
            idx = s.process_indices[k]
            executed[idx] = p.standardize(self.process[idx], s.process[k])
            quality[s.quality_indices[k]] = p.standardize(y, s.outputs[k])
            done[k] = 1
        bounds = np.stack([p.standardize(s.targets[:, i], s.output_cols) for i in range(2)], axis=1).ravel()
        obs = np.concatenate([onehot, p.standardize(self.raw, s.raw_cols),
            p.standardize(self.reference, s.process_cols), executed, quality, done, bounds]).astype(np.float32)
        if obs.shape != (197,) or not np.isfinite(obs).all():
            raise ValueError('Invalid observation')
        return obs

    def step(self, action):
        if self.stage >= 5:
            raise RuntimeError('reset required before step')
        k, s = self.stage, self.schema
        physical = self.adapter.decode(k, action)
        candidate = self.process.copy()
        candidate[s.action_indices[k]] = physical
        prediction = self.proxy.predict_stage(k, self.raw, candidate, self.history)
        reward = quality_reward(prediction, s.targets[s.quality_indices[k]])
        previous = self.process, self.history, self.stage
        try:
            self.process = candidate
            self.history = [*self.history, prediction.copy()]
            self.stage = k + 1
            obs = self._observation()
        except Exception:
            self.process, self.history, self.stage = previous
            raise
        record = dict(stage=k + 1, name=STAGES[k],
            parameters=dict(zip(s.process[k], map(float, candidate[s.process_indices[k]]))),
            quality=dict(zip(s.outputs[k], map(float, prediction))), reward=reward,
            next_state_dim=len(obs), terminated=self.stage == 5,
            action_mask=self.adapter.mask(k).tolist(), **self.metadata())
        self.records.append(record)
        return obs, reward, self.stage == 5, False, copy.deepcopy(record)
