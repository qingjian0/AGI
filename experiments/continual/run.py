"""Matched target budgets for continual learning with the existing HybridModel."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch

from agi_ai.train import batch, code, evidence, memory, predict, world
from agi_ai.unified import HybridModel

OLD_TRAIN = ("cognition", "composition", "world_model", "numeric_cognition")
OLD_TEST = ("evidence_calibration",)
NEW_TRAIN = ("test_cognition", "test_composition", "test_numeric_cognition")
NEW_TEST = ("test_world_model", "test_evidence_calibration")
SEEDS = (271, 349, 503, 601, 701)
INITIAL = 160
ADAPT = 120
TARGETS = 64


def loss(model, data):
    p, y = predict(model, data)
    return -p.gather(1, y[:, None]).clamp_min(1e-9).log().mean()


def score(model, panels):
    result = {}
    with torch.no_grad():
        for name, data in panels.items():
            p, y = predict(model, data)
            confidence, answer = p.max(1)
            result[name] = {
                "n": len(y),
                "accuracy": (answer == y).float().mean().item(),
                "bpb": float(-p.gather(1, y[:, None]).clamp_min(1e-9).log2().mean()),
                "confident_wrong": float(((answer != y) & (confidence >= .9)).float().mean()),
            }
    return result


def old_batch(step, old, size):
    if step % 4 == 0:
        return memory(size)
    if step % 4 == 1:
        return batch(world(size), size)
    if step % 4 == 2:
        return evidence(size)
    return batch(old, size)


def update(model, optimizer, objective):
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    optimizer.step()


def run(seed, old_train, old_test, new_train, new_test):
    torch.manual_seed(seed)
    model = HybridModel()
    opt = torch.optim.Adam(model.parameters(), lr=.025)
    for _ in range(INITIAL):
        data = (memory(64), world(16), evidence(64), batch(old_train, 64))
        update(model, opt, sum(loss(model, d) for d in data))
    torch.manual_seed(seed + 100000)
    panels = {"old_memory": memory(1024), "old_transition": world(256),
              "old_evidence": evidence(2048), "old_code": old_test,
              "new_code": new_test}
    initial = score(model, panels)
    state = deepcopy(model.state_dict())
    programs = {}
    # Identical new examples in the first 48 positions; only the remaining 16
    # target examples differ. Every adaptation step uses 64 labeled targets.
    torch.manual_seed(seed + 200000)
    data = [(batch(new_train, TARGETS), old_batch(i, old_train, 16)) for i in range(ADAPT)]
    for variant in ("new_only", "replay25"):
        candidate = HybridModel()
        candidate.load_state_dict(state)
        opt = torch.optim.Adam(candidate.parameters(), lr=.005)
        for new, replay in data:
            if variant == "new_only":
                objective = loss(candidate, new)
            else:
                x, v, k, y = new
                objective = .75 * loss(candidate, (x[:48], v[:48], k, y[:48]))
                objective = objective + .25 * loss(candidate, replay)
            update(candidate, opt, objective)
        programs[variant] = score(candidate, panels)
        if seed == SEEDS[0]:
            (Path(__file__).parent / f"{variant}_weights.json").write_text(
                json.dumps({k: v.tolist() for k, v in candidate.state_dict().items()}) + "\n"
            )
    return {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
            "initial": initial, "adapt": programs}


def main():
    torch.set_num_threads(1)
    old_train = code(OLD_TRAIN)
    old_test = code(OLD_TEST)
    new_train = code(NEW_TRAIN, Path("tests"))
    new_test = code(NEW_TEST, Path("tests"))
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for folder, files in ((Path("src/agi_ai"), OLD_TRAIN + OLD_TEST),
                                    (Path("tests"), NEW_TRAIN + NEW_TEST))
              for path in [folder / (f + ".py") for f in files]}
    for seed in SEEDS:
        result = run(seed, old_train, old_test, new_train, new_test)
        result.update({"base_sha": "71c9b470a826d8ad8cb5d2f6e56c6ad945f99a49",
                       "initial_updates": INITIAL, "adapt_updates": ADAPT,
                       "targets_per_adapt_update": TARGETS, "corpus_sha256": hashes,
                       "torch": torch.__version__, "device": "cpu"})
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
