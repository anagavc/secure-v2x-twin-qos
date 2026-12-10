"""Test-wide setup."""

import os

# LightGBM, scikit-learn and PyTorch each ship their own OpenMP runtime; on macOS, loading
# several and letting them start thread pools can deadlock (seen on the owner's M1).
# One thread per library avoids it and keeps the tests deterministic.
os.environ.setdefault("OMP_NUM_THREADS", "1")
