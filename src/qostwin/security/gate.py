"""The trust gate: forecast a flagged car without the twin (paper: mitigation).

When a detector flags a car, its reported position, and therefore the twin's channel at that
position, may be false. For those rows the gate uses the forecast of the same learner trained
without twin features (the measurement-only model, B2), which an attacker on the position cannot
move. The calibration layer then treats the gated forecast like any other.
"""

from __future__ import annotations

import numpy as np


def gate_quantiles(q_twin: np.ndarray, q_fallback: np.ndarray, flag: np.ndarray) -> np.ndarray:
    """Quantiles of the twin model, replaced by the fallback model's on flagged rows."""
    q_twin, q_fallback = np.asarray(q_twin, float), np.asarray(q_fallback, float)
    if q_twin.shape != q_fallback.shape:
        raise ValueError("both forecasts must have the same shape")
    flag = np.asarray(flag, bool)
    if flag.shape != (q_twin.shape[0],):
        raise ValueError("one flag per row is needed")
    return np.where(flag[:, None], q_fallback, q_twin)
