"""Connect learned numeric role pointers to the shared AutoWriter memory."""

import copy
import json
import math
import sysconfig
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.auto_writer import AutoWriter
from experiments.structure_reader.run import Reader, dataset
from experiments.structure_reader.transfer import combine

ROOT = Path(__file__).parent


class MemoryReader(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.reader = Reader()
        self.reader.classifier = nn.Identity()
        self.core = AutoWriter(width)
        self.head = nn.Sequential(nn.Linear(width * width, 64), nn.GELU(), nn.Linear(64, 2))

    def write_slots(self, slots):
        """Soft extension of AutoWriter.encode for four numeric role slots.

        A one-hot slot has exactly the same update as a discrete Core pair.
        """
        e = F.normalize(self.core.embedding.weight, dim=-1)
        keys = e[128:132].expand(len(slots), -1, -1)
        values = slots @ e[:10]
        pairs = torch.stack((keys, values), 2)
        probabilities = self.core.router(pairs.mean(1).flatten(1)).softmax(-1)
        writers = [
            (self.core.write, self.core.score),
            *zip(self.core.extra_write, self.core.extra_score, strict=True),
        ]
        logits = torch.stack([score(write(keys)) for write, score in writers], dim=-1)
        rates = (logits * probabilities[:, None, None, :]).sum(-1).sigmoid()
        state = e.new_zeros(len(slots), e.size(1), e.size(1))
        for key, value, rate in zip(keys.unbind(1), values.unbind(1), rates.unbind(1), strict=True):
            key = key.unsqueeze(1)
            residual = value.unsqueeze(1) - key.bmm(state)
            state = state + key.transpose(1, 2).bmm(residual * rate.unsqueeze(1))
        return state

    def forward(self, ids, digits, oracle=None):
        pointers, slots = self.reader(ids, digits, oracle)
        state = self.write_slots(slots.reshape(-1, 4, 10))
        return pointers, self.head(state.flatten(1))


@torch.no_grad()
def evaluate(model, data, windows):
    ids, digits, roles, labels = data
    exact = correct = oracle = 0
    for ix in torch.arange(len(ids)).split(64):
        p, z = model(ids[ix], digits[ix])
        _, o = model(ids[ix], digits[ix], roles[ix])
        exact += int((p.argmax(-1) == roles[ix]).all(1).sum())
        correct += int((z.argmax(1) == labels[ix]).sum())
        oracle += int((o.argmax(1) == labels[ix]).sum())
    loss = sum(
        float(F.cross_entropy(model.core.language(w[:, :-1]), w[:, -1], reduction="sum"))
        for w in windows.split(32)
    )
    return {
        "n": len(ids),
        "all_pointers": exact,
        "correct": correct,
        "oracle_correct": oracle,
        "byte_bpb": loss / len(windows) / math.log(2),
    }


def main():
    torch.set_num_threads(1)
    train = combine([dataset(111, 4096, False), dataset(112, 4096, True)])
    held = dataset(223, 1024, "branch")
    seen = dataset(224, 1024, True)
    root = Path(sysconfig.get_path("stdlib"))
    source = torch.tensor(list((root / "ast.py").read_bytes())).unfold(0, 11, 1)
    test = torch.tensor(list((root / "csv.py").read_bytes())).unfold(0, 11, 1)
    test = test[:: max(1, len(test) // 1024)][:1024]
    rows = []
    for seed in (51, 71, 89):
        torch.manual_seed(seed)
        initial = MemoryReader()
        pretrain = torch.optim.AdamW(initial.core.parameters(), lr=0.003)
        for _ in range(200):
            w = source[torch.randint(len(source), (32,))]
            loss = F.cross_entropy(initial.core.language(w[:, :-1]), w[:, -1])
            pretrain.zero_grad()
            loss.backward()
            pretrain.step()
        pretrained = copy.deepcopy(initial.core.state_dict())
        with torch.no_grad():
            baseline = (
                sum(
                    float(
                        F.cross_entropy(initial.core.language(w[:, :-1]), w[:, -1], reduction="sum")
                    )
                    for w in test.split(32)
                )
                / len(test)
                / math.log(2)
            )
        for weight in (0.0, 0.05):
            torch.manual_seed(seed)
            model = MemoryReader()
            model.core.load_state_dict(pretrained)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            for _ in range(800):
                idx = torch.randint(len(train[0]), (64,))
                ids, digits, roles, labels = (v[idx] for v in train)
                p, z = model(ids, digits)
                loss = F.cross_entropy(p.flatten(0, 1), roles.flatten()) + F.cross_entropy(
                    z, labels
                )
                # Draw in both arms so data sampling stays matched.
                w = source[torch.randint(len(source), (32,))]
                if weight:
                    loss = loss + weight * F.cross_entropy(model.core.language(w[:, :-1]), w[:, -1])
                opt.zero_grad()
                loss.backward()
                opt.step()
            rows.append(
                {
                    "seed": seed,
                    "byte_weight": weight,
                    "before_byte_bpb": baseline,
                    "seen_style": evaluate(model, seen, test),
                    "held_branch": evaluate(model, held, test),
                }
            )
    (ROOT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
