"""Lesson 127: detect a missing Boolean interaction and expand a hypothesis family."""
import json
import numpy as np


def run(seed, noise=0.02, trials=1000):
    rng = np.random.default_rng(seed)
    x = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(int)
    old = np.array([(x @ np.array([(j >> k) & 1 for k in range(4)]) + (j >> 4)) % 2
                    for j in range(32)])
    interaction = x[:, 0] * x[:, 3]
    expanded = np.concatenate([old, old ^ interaction], axis=0)
    scores = []
    for family in (old, expanded[32:]):
        for idx in range(32):
            clean = family[idx]
            for _ in range(trials // 64 + 1):
                seen = rng.choice(16, 12, replace=False)
                unseen = np.array([i for i in range(16) if i not in seen])
                y = clean[seen] ^ (rng.random(12) < noise)
                error = (old[:, seen] != y).sum(axis=1)
                best_error = int(error.min())
                # Calibrate a conservative threshold against 12 observations.
                alarm = best_error >= 2
                widened = (expanded[:, seen] != y).sum(axis=1)
                chosen = expanded[int(widened.argmin())] if alarm else old[int(error.argmin())]
                scores.append((int(family is not old), int(alarm),
                               float(np.mean(chosen[unseen] == clean[unseen])),
                               float(np.mean(old[int(error.argmin()), unseen] == clean[unseen]))))
    a = np.array(scores)
    return {
        'known_false_alarm': float(a[a[:, 0] == 0, 1].mean()),
        'unknown_detection': float(a[a[:, 0] == 1, 1].mean()),
        'known_unseen_accuracy': float(a[a[:, 0] == 0, 2].mean()),
        'unknown_unseen_accuracy_after_expansion': float(a[a[:, 0] == 1, 2].mean()),
        'unknown_unseen_accuracy_old_library': float(a[a[:, 0] == 1, 3].mean()),
        'n_known': int((a[:, 0] == 0).sum()),
        'n_unknown': int((a[:, 0] == 1).sum()),
    }


if __name__ == '__main__':
    result = {'description': 'Fixed library of 32 affine functions; novelty is an x0*x3 interaction',
              'noise': 0.02, 'observations': 12, 'unseen_inputs': 4,
              'seeds': [run(i) for i in range(5)]}
    with open('native_cognition_127_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
