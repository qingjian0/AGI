"""Summarize full generated trajectories without any model/test-time adaptation."""
import json
from pathlib import Path

ROOT = Path(__file__).parent


def common_prefix(a, b):
    length = 0
    for x, y in zip(a, b):
        if x != y:
            break
        length += 1
    return length


def aggregate(panel):
    truth, guess, n, pairs, rank, bpb_weighted, total_bytes = [], [], 0, 0, 0, 0., 0
    exact = paired = 0
    for row in panel.values():
        a = list(map(bytes.fromhex, row['answers']))
        b = list(map(bytes.fromhex, row['generated']))
        exact += row['model']['exact']
        paired += row['model']['paired_exact']
        n += row['n']
        pairs += row['pairs']
        rank += row['paired_rank']
        count = sum(map(len, a))
        bpb_weighted += row['answer_bpb'] * count
        total_bytes += count
        truth.extend(a)
        guess.extend(b)
    return {'exact':exact, 'n':n,'paired_exact':paired,'pairs':pairs,'paired_rank':rank,
            'answer_bpb':bpb_weighted/total_bytes,
            'first_byte_correct':sum(a[:1]==b[:1] for a,b in zip(truth,guess,strict=True)),
            'first_two_correct':sum(a[:2]==b[:2] for a,b in zip(truth,guess,strict=True)),
            'prefix_fraction':sum(common_prefix(a,b) for a,b in zip(truth,guess,strict=True))/total_bytes,
            'terminated':sum(b.endswith(b'\n') for b in guess),
            'generated_bytes':sum(map(len,guess)), 'target_bytes':total_bytes}


def main():
    record=json.loads((ROOT/'results.json').read_text())
    output=[]
    for row in record['rows']:
        summary={k:row[k] for k in ('seed','mode','updates','train_seconds','rollout_n','rollout_correct')}
        summary.update({k:aggregate(row[k]) for k in ('same','long','held','independent')})
        summary['code_bpb']=row['old_tasks']['language']['bpb']
        summary['old_exact']={k:row['old_tasks'][k]['greedy_exact'] for k in ('semantic','memory','correction')}
        output.append(summary)
    (ROOT/'summary.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__ == '__main__':
    main()
