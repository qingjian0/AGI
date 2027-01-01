"""Fixed beam-width search diagnostic; no candidate answers or result lengths."""
import json
from pathlib import Path

import torch

from experiments.adaptive_cognition_training.run import HELD, TRAIN, prompt
from experiments.copy_sequence_risk.run import build_panel, load_model, prior_calls

ROOT = Path(__file__).parent


@torch.no_grad()
def beams(model, prefix, width=4, limit=24):
    """Rank by full cumulative log likelihood; completed beams remain in pool."""
    pool = [(b'', 0.)]
    for _ in range(limit):
        active = [(s, v) for s,v in pool if not s.endswith(b'\n')]
        if not active:
            break
        ids = torch.tensor([list(prefix+s) for s,_ in active])
        logits = model(ids)[:, -1].log_softmax(-1)
        values, tokens = logits.topk(width, dim=1)
        nxt = [(s,v) for s,v in pool if s.endswith(b'\n')]
        for (s, v), vv, tt in zip(active, values.tolist(), tokens.tolist(), strict=True):
            nxt.extend((s+bytes([k]), v+score) for score,k in zip(vv,tt,strict=True))
        pool = sorted(nxt,key=lambda p:p[1],reverse=True)[:width]
    return pool


def main():
    torch.set_num_threads(1)
    # Identical panel construction to primary experiment; use first family pair
    # in each family, not selected by model results.
    same, exclusion = build_panel(TRAIN,66311,6,prior_calls(),False)
    _, exclusion = build_panel(TRAIN,66312,6,exclusion,True)
    held, _ = build_panel(HELD,66313,6,exclusion,True)
    results = []
    for mode in ('inherited','nll','on_policy'):
        model = load_model() if mode=='inherited' else load_model(ROOT/f'{mode}_311.npz')
        model.eval()
        rr = []
        for split, panel in (('same',same),('held',held)):
            for name, rows in panel.items():
                for c,s in rows[:2]:
                    beam = beams(model,prompt(c,s))
                    rr.append({'family':name,'split':split,'actual':c.result.hex(),
                               'hypotheses':[[g.hex(),v] for g,v in beam],
                               'exact':beam[0][0]==c.result,
                               'oracle_in_beam':any(g==c.result for g,_ in beam)})
        results.append({'mode':mode,'rows':rr})
        print(mode,sum(row['exact'] for row in rr),sum(row['oracle_in_beam'] for row in rr),len(rr),flush=True)
    (ROOT/'beam_diagnostic.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
