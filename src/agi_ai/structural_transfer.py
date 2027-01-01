"""Learn reusable low-rank relation features from distinct supervised tasks.

The outer-product feature family and representation rank are supplied. No
target test outcomes are used to discover the relation subspace.
"""

import numpy as np


def relation_features(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.ndim != 2 or right.ndim != 2 or len(left) != len(right):
        raise ValueError("expected two matrices with matching batch")
    return (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)


def ridge(x, y, penalty=1.0):
    """Isotropic ridge, algebraically equivalent primal/dual estimators."""
    if penalty <= 0:
        raise ValueError("positive penalty required")
    if x.shape[0] < x.shape[1]:
        return x.T @ np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), y)
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def learn_shared(tasks, rank, penalty=1.0):
    """Fit separate source laws then learn their common linear span."""
    laws = np.stack([ridge(x, y, penalty) for x, y in tasks])
    if not 1 <= rank <= min(laws.shape):
        raise ValueError("rank outside source span")
    _, singular, vectors = np.linalg.svd(laws, full_matrices=False)
    return vectors[:rank].T, singular


def adapt(features, responses, basis, penalty=1.0):
    """Fit a new task-specific law in the learned representation."""
    return basis @ ridge(features @ basis, responses, penalty)


def select_transfer(features, responses, basis, penalty=1.0):
    """Use support-only LOO error to choose raw, hard or soft shared prior.

    Soft prior has feature covariance I + 100 U U^T. Its full-dimensional
    residual permits out-of-subspace learning, but imposes a bias.
    """
    x, y = features, responses
    proj = x @ basis
    raw_kernel = x @ x.T
    shared_kernel = proj @ proj.T
    models = (("raw", raw_kernel, x.T),
              ("hard", shared_kernel, basis @ proj.T),
              ("soft", raw_kernel + 100 * shared_kernel, x.T + 100 * basis @ proj.T))
    best = None
    for label, kernel, cross in models:
        inverse = np.linalg.solve(kernel + penalty * np.eye(len(x)), np.eye(len(x)))
        dual = inverse @ y
        score = float(np.mean((dual / np.diag(inverse))**2))
        if best is None or score < best[0]:
            best = score, cross @ dual, label
    return best[1], best[2]
