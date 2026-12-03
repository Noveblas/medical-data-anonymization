"""Random seed helpers."""
from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Fix the seeds of Python and NumPy so every run gives the same result.

    scikit-learn functions also receive the seed explicitly (random_state=seed).
    """
    random.seed(seed)
    np.random.seed(seed)
