"""Active per-task row alignment using known binary-sign bilinear probes.

Requires controlled input interventions and a supplied one-operand permutation
family. No access to the true permutation or target test labels.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from agi_ai.structural_transfer import ridge


@dataclass(frozen=True)
class Alignment:
    basis: np.ndarray
    permutation: np.ndarray
    features: np.ndarray
    responses: np.ndarray


def align_task(source, d, observe, rng, *, aggregate=8, rounds=3, adaptive=True):
    """Use sum invariance to estimate task law, then recover row assignment.

    Every probe is a binary sign vector pair. One aggregate query estimates
    the sum of all row outputs; a sign flip of one coordinate reveals its
    row contribution. Each round costs d+1 oracle labels.
    """
    source = np.asarray(source, dtype=float)
    if source.ndim != 2 or source.shape[0] != d*d or d < 2:
        raise ValueError("invalid source shape")
    blocks = source.reshape(d, d, -1)
    rank = blocks.shape[-1]
    summed = blocks.sum(0)
    if aggregate < rank or rounds < 1 or np.linalg.matrix_rank(summed) < rank:
        raise ValueError("aggregate projection is not identifiable")
    all_features, all_labels = [], []
    ones = np.ones(d)

    def ask(a, b):
        y = float(observe(a, b))
        all_features.append(np.outer(a, b).ravel())
        all_labels.append(y)
        return y

    # Select aggregate design adaptively from random sign candidates,
    # maximizing minimum eigenvalue of the design Gram matrix.
    candidate = rng.choice((-1., 1.), size=(256, d))
    projected = candidate @ summed
    # Independent greedy D-optimal design, with known source basis.
    gram = .05*np.eye(rank)
    choices = []
    for _ in range(aggregate):
        score = np.einsum("ni,ij,nj->n", projected, np.linalg.inv(gram), projected)
        idx = int(score.argmax()) if adaptive else int(rng.integers(len(candidate)))
        choices.append(candidate[idx])
        gram += np.outer(projected[idx], projected[idx])
    responses = [ask(ones, b) for b in choices]
    theta = ridge(np.asarray(choices) @ summed, np.asarray(responses), .01)
    estimated = np.einsum("ijk,k->ij", blocks, theta)
    measured, predicted = [], []
    distance = np.zeros((d, d))
    offdiag = ~np.eye(d, dtype=bool)
    for _ in range(rounds):
        candidate = rng.choice((-1., 1.), size=(256, d))
        predictions = candidate @ estimated.T
        delta = (predictions[:, :, None] - predictions[:, None, :]) ** 2
        gain = (distance[None] + delta)[:, offdiag].min(1)
        idx = int(gain.argmax()) if adaptive else int(rng.integers(len(candidate)))
        b = candidate[idx]
        reference = ask(ones, b)
        obs = []
        for i in range(d):
            a = ones.copy()
            a[i] = -1
            obs.append((reference - ask(a, b))/2)
        measured.append(obs)
        predicted.append(predictions[idx])
        distance += delta[idx]
    costs = ((np.array(measured)[:, :, None] - np.array(predicted)[:, None, :]) ** 2).sum(0)
    rows, cols = linear_sum_assignment(costs)
    perm = np.empty(d, dtype=int)
    perm[rows] = cols
    return Alignment(blocks[perm].reshape(source.shape), perm,
                     np.stack(all_features), np.array(all_labels))


def fit_task(alignment, source, validation_features, validation_responses, penalty=.1):
    """Select prior using withheld calibration labels, then refit on all labels."""
    x, y = alignment.features, alignment.responses
    xv, yv = validation_features, validation_responses
    candidates = {"raw": None, "unaligned": source, "aligned": alignment.basis}
    errors = {}
    for name, basis in candidates.items():
        z = x if basis is None else x @ basis
        w = ridge(z, y, penalty)
        pred = xv @ w if basis is None else xv @ basis @ w
        errors[name] = float(np.mean((pred-yv)**2))
    selected = min(errors, key=errors.get)
    basis = candidates[selected]
    xx, yy = np.concatenate((x, xv)), np.concatenate((y, yv))
    w = ridge(xx if basis is None else xx @ basis, yy, penalty)
    return (w if basis is None else basis @ w), selected, errors
