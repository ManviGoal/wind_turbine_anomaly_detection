"""Scale helpers for residual and input standardization."""
import numpy as np
import pandas as pd


def is_near_constant(values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return True
    scale = max(abs(float(values.median())), 1.0)
    return float(values.max() - values.min()) <= scale * 1e-8


def relative_std_floor(reference_values):
    values = pd.to_numeric(reference_values, errors="coerce").dropna()
    if values.empty:
        return float(np.finfo(float).eps)
    magnitude = max(abs(float(values.median())), 1.0)
    data_range = float(values.max() - values.min())
    return max(data_range * 1e-2, magnitude * 1e-12, float(np.finfo(float).eps))


def std_with_floor(values, reference_values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    standard_deviation = float(values.std()) if len(values) > 1 else 0.0
    return max(standard_deviation, relative_std_floor(reference_values))
