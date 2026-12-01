import re
import numpy as np
import pandas as pd
from .config import FIXED, STAGES


class ProcessSchema:
    def __init__(self, root, ckpt):
        self.stages = ckpt['stage_configs']
        self.columns = ckpt['all_columns']
        self.raw_cols = [c for c in self.stages[0]['param_cols'] if not c.startswith('1_')]
        self.process = [[c for c in s['param_cols'] if c not in self.raw_cols] for s in self.stages]
        self.process_cols = sum(self.process, [])
        self.outputs = [s['output_cols'] for s in self.stages]
        self.output_cols = sum(self.outputs, [])
        self.fixed_cols = FIXED
        self.actions = [[c for c in cols if c not in FIXED] for cols in self.process]
        if [len(c) for c in self.actions] != [2, 4, 5, 13, 11] or len(self.raw_cols) != 8:
            raise ValueError('Unexpected action/raw schema')
        if [len(c) for c in self.outputs] != [3, 2, 2, 11, 15]:
            raise ValueError('Unexpected quality schema')
        params = pd.read_excel(root / 'data/字段参数对照.xlsx').set_index('字段名')
        quality = pd.read_excel(root / 'data/质量指标对照表.xlsx').set_index('字段名')
        self.low, self.high = [], []
        for cols in self.actions:
            self.low.append(params.loc[cols, '合格下限'].to_numpy(dtype=np.float32))
            self.high.append(params.loc[cols, '合格上限'].to_numpy(dtype=np.float32))
        self.targets = []
        for c in self.output_cols:
            values = re.findall(r'\d+(?:\.\d+)?', str(quality.loc[c].iloc[-1]))
            if len(values) != 2:
                raise ValueError(f'Invalid quality interval: {c}')
            self.targets.append([float(v) for v in values])
        self.targets = np.array(self.targets, dtype=np.float32)
        if not np.isfinite(self.targets).all() or not (self.targets[:, 1] > self.targets[:, 0]).all():
            raise ValueError('Invalid quality bounds')
        for lo, hi in zip(self.low, self.high):
            if not np.isfinite([lo, hi]).all() or not (hi > lo).all():
                raise ValueError('Invalid action bounds')
        self.process_indices = [[self.process_cols.index(c) for c in cols] for cols in self.process]
        self.action_indices = [[self.process_cols.index(c) for c in cols] for cols in self.actions]
        self.quality_indices = [[self.output_cols.index(c) for c in cols] for cols in self.outputs]
        self.names = {c: str(params.loc[c].iloc[0]) for c in self.process_cols}
        self.quality_names = {c: str(quality.loc[c].iloc[0]) for c in self.output_cols}

    def manifest(self):
        return [dict(stage=STAGES[k], inputs=self.process[k], actions=self.actions[k],
                     bounds=list(zip(self.low[k].tolist(), self.high[k].tolist())),
                     outputs=self.outputs[k]) for k in range(5)]
