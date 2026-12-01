"""Training-only empirical search restrictions, NOT a confidence guarantee.

No labels or future measurements enter the 43D support metric. Restrict both
individual ranges and joint raw-material/35-parameter combinations. A rejected
baseline cannot be silently replaced with another batch or altered past actions.
"""
import numpy as np


class UnsupportedPlan(ValueError):
    pass


class EmpiricalSupportRegion:
    def __init__(self, schema, training_frame):
        self.schema = schema
        self.columns = sum(schema.actions, [])
        self.raw_columns = schema.raw_cols
        self.process_indices = [schema.process_cols.index(c) for c in self.columns]
        self.training = training_frame[self.raw_columns + self.columns].to_numpy(float)
        self.center = np.median(self.training, axis=0)
        self.scale = self.training.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.
        self.z = (self.training - self.center) / self.scale
        d = np.sqrt(np.mean((self.z[:, None] - self.z[None, :]) ** 2, axis=2))
        np.fill_diagonal(d, np.inf)
        # Fixed ex ante rule, calibrated without test labels or policy outcomes.
        self.radius = float(np.quantile(d.min(axis=1), .95))
        lo = np.concatenate(schema.low).astype(float)
        hi = np.concatenate(schema.high).astype(float)
        self.low = np.maximum(self.training[:, 8:].min(axis=0), lo)
        self.high = np.minimum(self.training[:, 8:].max(axis=0), hi)
        if (self.low > self.high).any():
            raise UnsupportedPlan('Historical and engineering bounds do not intersect')

    def assess(self, raw, process):
        raw, process = np.asarray(raw), np.asarray(process)
        if raw.shape != (8,) or process.shape != (40,):
            raise ValueError('Invalid support input dimensions')
        actions = process[self.process_indices]
        x = np.concatenate([raw, actions])
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite support input')
        z = (x - self.center) / self.scale
        distance = float(np.sqrt(np.mean((self.z - z) ** 2, axis=1)).min())
        outside = (actions < self.low - 1e-9) | (actions > self.high + 1e-9)
        raw_outside = (raw < self.training[:, :8].min(axis=0)) | (raw > self.training[:, :8].max(axis=0))
        return dict(accepted=bool(not outside.any() and not raw_outside.any() and distance <= self.radius),
            distance=distance, radius=self.radius,
            outside_fields=[c for c, bad in zip(self.columns, outside) if bad],
            raw_outside_fields=[c for c, bad in zip(self.raw_columns, raw_outside) if bad])

    def clip_box(self, process):
        result = np.asarray(process, float).copy()
        result[self.process_indices] = np.clip(result[self.process_indices], self.low, self.high)
        return result

    def restrict_stage(self, raw, current_plan, proposed_plan, stage):
        """Backtrack only current-stage controls; never change past/future inputs."""
        current_plan = np.asarray(current_plan, float)
        proposed_plan = np.asarray(proposed_plan, float)
        if not self.assess(raw, current_plan)['accepted']:
            raise UnsupportedPlan('Baseline outside empirical support; refuse search')
        idx = self.schema.action_indices[stage]
        desired = self.clip_box(proposed_plan)
        for fraction in [1., .5, .25, .125, .0625, .03125, 0.]:
            candidate = current_plan.copy()
            candidate[idx] += fraction * (desired[idx] - current_plan[idx])
            assessment = self.assess(raw, candidate)
            if assessment['accepted']:
                return candidate, dict(**assessment, accepted_fraction=fraction)
        raise UnsupportedPlan('No supported candidate')

    def manifest(self):
        return dict(status='empirical_support_only_not_validated_trust', columns=self.columns,
            raw_columns=self.raw_columns, low=self.low.tolist(), high=self.high.tolist(),
            scale=self.scale.tolist(), center=self.center.tolist(), radius=self.radius,
            rule='intersection(train min/max, engineering bounds) + 43D normalized RMS nearest-neighbor distance',
            calibration='95th percentile leave-one-out nearest-neighbor distance on 96 training rows',
            quality_labels_used=False, future_measurements_used=False)
