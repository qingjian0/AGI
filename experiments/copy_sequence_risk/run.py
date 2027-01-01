"""On-policy sequence-ranking objective against actual model-generated errors."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import _greedy, make_pairs
from agi_ai.sequence_data import SequenceData
from experiments.adaptive_cognition_training.run import (
    HELD,
    TRAIN,
    Example,
    digest,
    encode,
    eval_panel,
    new_model,
    old_loss,
    pair,
    panel,
    prompt,
    support,
)
from experiments.unified_sequence.run import evaluate as old_evaluate

BASE = Path(__file__).parents[1] / 'adaptive_cognition_training' / 'copy31.npz'


def load_model(path=BASE):
    model = new_model('copy31')
    with np.load(path, allow_pickle=False) as saved:
        model.load_state_dict({k: torch.tensor(saved[k]) for k in saved.files})
    return model


def sequence_scores(model, batch):
    """Per-answer mean log likelihood; no gradient through discrete sampling."""
    x, y, seen, target = batch
    logits = model(x, mask=seen)
    token = logits.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1)
    return (token * target).sum(1) / target.sum(1)


def contrast_loss(good, bad, changed):
    """Only penalize generated strings that actually differ from references."""
    weights = changed.to(good.dtype)
    return (F.softplus(.5 + bad - good) * weights).sum() / weights.sum().clamp_min(1)


def candidate_rows(rows, generated):
    return [(Example(c.family, c.call, g), s)
            for (c, s), g in zip(rows, generated, strict=True)]


def prior_calls():
    """Reconstruct inherited training calls and support, not just query hashes."""
    unique = set()
    prior = json.loads((BASE.parent / 'results.json').read_text())
    seed, count = prior['rows'][0]['seed'], prior['rows'][0]['updates']
    rng = random.Random(seed)
    excl = {c.call for p in (panel(TRAIN, 9418), panel(HELD, 9419))
            for cases in p.values() for c, _ in cases}
    for _ in range(count):
        for _ in range(3):
            f = rng.choice(tuple(TRAIN))
            a, b = pair(f, rng, forbidden=excl)
            s = support(f, rng, excl | {a.call, b.call})
            unique.update((a.call, b.call, *(c.call for c in s)))
    return unique


def build_panel(families, seed, n, forbidden, long):
    rng = random.Random(seed)
    output, used = {}, set(forbidden)
    for f in families:
        for _ in range(n):
            a, b = pair(f, rng, long=long, forbidden=used)
            used.update((a.call, b.call))
            s = support(f, rng, used)
            used.update(c.call for c in s)
            output.setdefault(f, []).extend([(a, s), (b, s)])
    return output, used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--seeds', nargs='+', type=int, default=[311, 313])
    parser.add_argument('--pairs', type=int, default=6)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    inherited = prior_calls()
    same, exclusion = build_panel(TRAIN, 66311, args.pairs, inherited, False)
    long, exclusion = build_panel(TRAIN, 66312, args.pairs, exclusion, True)
    held, exclusion = build_panel(HELD, 66313, args.pairs, exclusion, True)
    ext = {f: [c for p in ps for c in p] for f, ps in make_pairs(seed=3356, pairs=4).items()}
    results = []
    for seed in args.seeds:
        data = SequenceData(seed=seed)
        rng = random.Random(seed)
        tasks = ('language', 'semantic', 'memory', 'correction')
        held_old = {t: data.batch(t, split='held', batch_size=32,
                                 rng=random.Random(50000 + i)) for i, t in enumerate(tasks)}
        old_rngs = {t: random.Random(seed * 100 + i) for i, t in enumerate(tasks)}
        batches = []
        queries = set()
        for step in range(args.steps):
            rr = []
            for j in range(2):
                f = rng.choice(tuple(TRAIN))
                a, b = pair(f, rng, long=(step+j)%3 == 0, forbidden=exclusion | queries)
                s = support(f, rng, exclusion | {a.call, b.call})
                queries.update((a.call, b.call))
                rr.extend([(a, s), (b, s)])
            batches.append((rr, encode(rr),
                            {t: data.batch(t, batch_size=2, rng=old_rngs[t]) for t in tasks}))
        for mode in ('inherited', 'nll', 'on_policy'):
            model = load_model()
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            trace = []
            start = perf_counter()
            n_generated = n_correct = n_bytes = 0
            if mode != 'inherited':
                for step, (rr, true, old) in enumerate(batches):
                    # Unconstrained greedy trajectories, including naturally emitted newline.
                    # Matching baseline runs the same procedure but sets rank weight to zero.
                    guesses = _greedy(model, [prompt(*r) for r in rr], limit=16)
                    changed = torch.tensor([g != c.result for g, (c, _) in zip(guesses, rr, strict=True)])
                    assert all(len(g) > 0 for g in guesses)
                    n_generated += len(guesses)
                    n_correct += int((~changed).sum())
                    n_bytes += sum(len(g) for g in guesses)
                    opt.zero_grad(set_to_none=True)
                    good = sequence_scores(model, true)
                    bad = sequence_scores(model, encode(candidate_rows(rr, guesses)))
                    risk = contrast_loss(good, bad, changed)
                    loss = -.6 * good.mean() + (.4 if mode == 'on_policy' else 0) * risk
                    loss += sum(w * old_loss(model, old[t])
                                for t,w in zip(tasks, (.2,.05,.075,.075), strict=True))
                    assert torch.isfinite(loss)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                    if (step+1)%20 == 0:
                        trace.append({'step':step+1,'nll':float(-good.detach().mean()),
                                      'risk':float(risk.detach()), 'rollout_exact_so_far':n_correct})
            elapsed = perf_counter()-start
            record = {'seed':seed,'mode':mode,'updates':0 if mode=='inherited' else args.steps,
                      'train_seconds':elapsed,'rollout_n':n_generated,'rollout_correct':n_correct,
                      'rollout_bytes':n_bytes,'curve':trace,
                      'parameters':sum(p.numel() for p in model.parameters()),
                      'old_tasks':old_evaluate(model,held_old),'same':eval_panel(model,same),
                      'long':eval_panel(model,long),'held':eval_panel(model,held),
                      'independent':eval_panel(model,ext,old=True)}
            if mode != 'inherited':
                path=args.out/f'{mode}_{seed}.npz'
                np.savez_compressed(path, **{k:v.detach().numpy() for k,v in model.state_dict().items()})
                record['weight_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                restored=load_model(path)
                assert old_evaluate(restored,held_old)==record['old_tasks']
            results.append(record)
            blob={'rows':results, 'same_sha256':digest(same), 'long_sha256':digest(long),
                  'held_sha256':digest(held), 'parent_sha256':hashlib.sha256(BASE.read_bytes()).hexdigest(),
                  'inherited_distinct_calls':len(inherited), 'training_rollout_limit':16,'eval_limit':24,
                  'train_families':list(TRAIN), 'held_families':list(HELD), 'language':data.manifest()}
            (args.out/'results.json').write_text(json.dumps(blob,indent=2)+'\n')
            print(seed, mode, round(elapsed,2), [(k,sum(f['model']['exact'] for f in record[k].values()))
                  for k in ('same','long','held','independent')],flush=True)


if __name__ == '__main__':
    main()
