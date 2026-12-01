"""Reject obvious physical violations; never repair or clip predictions."""
import numpy as np


def screen_quality(schema, quality):
    values = np.asarray(quality, dtype=float)
    if values.shape != (33,) or not np.isfinite(values).all():
        return dict(accepted=False, rejected_fields=['invalid_shape_or_nonfinite'])
    percentages = np.array(['%' in schema.quality_names[c] or '率' in schema.quality_names[c]
                            or '含水' in schema.quality_names[c] for c in schema.output_cols])
    invalid = (values < 0) | (percentages & (values > 100))
    return dict(accepted=bool(not invalid.any()),
                rejected_fields=[c for c, bad in zip(schema.output_cols, invalid) if bad])
