"""Construct LogisticRegression across the penalty and alpha APIs."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression


def make_logistic(
    *,
    unpenalized: bool,
    seed: int,
    max_iter: int,
    C: float | None = None,
    alpha: float | None = None,
) -> LogisticRegression:
    """L2 logistic regression, or an unpenalized linear probe.

    scikit-learn 1.8 deprecates ``penalty`` and 1.10 replaces ``C`` with
    ``alpha``. The kwargs follow whichever signature is installed.
    """
    if C is not None and alpha is not None:
        raise ValueError("pass only one of C and alpha")
    if C is not None and C <= 0:
        raise ValueError("C must be positive")
    if alpha is not None and alpha < 0:
        raise ValueError("alpha must be >= 0")

    parameters = inspect.signature(LogisticRegression).parameters
    kwargs: dict[str, object] = {
        "solver": "lbfgs",
        "max_iter": max_iter,
        "random_state": seed,
    }
    if "penalty" in parameters:
        if unpenalized:
            kwargs["penalty"] = None
        else:
            kwargs["penalty"] = "l2"
            if alpha is not None:
                kwargs["C"] = 1.0 / alpha if alpha > 0 else np.inf
            elif C is not None:
                kwargs["C"] = C
    elif unpenalized:
        if "alpha" in parameters:
            kwargs["alpha"] = 0.0
        else:
            kwargs["C"] = np.inf
    elif alpha is not None and "alpha" in parameters:
        kwargs["alpha"] = alpha
    elif C is not None and "alpha" in parameters:
        kwargs["alpha"] = 0.0 if np.isinf(C) else 1.0 / C
    elif C is not None and "C" in parameters:
        kwargs["C"] = C

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        return LogisticRegression(**kwargs)
