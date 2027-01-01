"""Conditional transfer across environments with a shared unknown coordinate permutation."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from agi_ai.structural_transfer import adapt, ridge


def align_left(source, target, d):
    """Match within-row projector blocks, invariant to basis rotations.

    Both bases must be orthonormal, each shaped [d*d, rank]. The hypothesis
    class is a permutation of one operand, common to all calibration tasks.
    No target permutation or target evaluation labels are supplied.
    """
    source, target = np.asarray(source), np.asarray(target)
    if (d < 2 or source.ndim != 2 or source.shape != target.shape
            or source.shape[0] != d * d):
        raise ValueError("incompatible relation bases")
    if not all(np.allclose(b.T @ b, np.eye(b.shape[1]), atol=1e-6)
               for b in (source, target)):
        raise ValueError("orthonormal columns required")
    a, b = (x.reshape(d, d, -1) for x in (source, target))
    pa, pb = (x @ x.transpose(0, 2, 1) for x in (a, b))
    costs = ((pb[:, None] - pa[None]) ** 2).sum((2, 3))
    rows, columns = linear_sum_assignment(costs)
    perm = np.empty(d, dtype=int)
    perm[rows] = columns
    aligned = a[perm].reshape(source.shape)
    discrepancy = float(np.linalg.norm(aligned @ aligned.T - target @ target.T))
    return aligned, perm, discrepancy


def choose_basis(validation, candidates, penalty=1.0):
    """Choose prior by separate calibration-task held-out prediction.

    Each tuple contains support features/labels and validation features/labels.
    None denotes raw ridge; target evaluation examples are never used.
    """
    if not validation or not candidates:
        raise ValueError("validation and candidates required")
    scores = {}
    for label, basis in candidates.items():
        errors = []
        for x, y, xt, yt in validation:
            w = ridge(x, y, penalty) if basis is None else adapt(x, y, basis, penalty)
            errors.append(float(np.mean((xt @ w - yt) ** 2)))
        scores[label] = float(np.mean(errors))
    best = min(scores, key=scores.get)
    return best, candidates[best], scores
