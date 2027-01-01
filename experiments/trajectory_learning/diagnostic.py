"""Score actual free-run trace states separately from complete trace exactness."""
import json
from pathlib import Path


def decode(raw):
    value = bytes.fromhex(raw)
    if not value.endswith(b"\n"):
        return None
    atoms = value[:-1].split(b",")
    try:
        numbers = [int(atom) for atom in atoms]
    except ValueError:
        return None
    # Strict canonical integer formatting, preventing permissive parsing from
    # giving credit to malformed output (e.g. spaces, plus signs, leading zero).
    if ",".join(map(str, numbers)).encode()+b"\n" != value:
        return None
    return numbers


def summarize(data):
    output = []
    for row in data["rows"]:
        scores = {}
        for name, panel in row["panels"].items():
            traces = panel["trace"]
            finals = panel["final"]
            valid = first = last = consistent = all_positions = 0
            state_num = state_den = 0
            for generated, expected, free_final in zip(traces["outputs"], traces["answers"], finals["outputs"], strict=True):
                actual = decode(expected)
                observed = decode(generated)
                direct = decode(free_final)
                assert actual is not None
                state_den += len(actual)
                if observed is None or len(observed) != len(actual):
                    continue
                valid += 1
                first += observed[0] == actual[0]
                last += observed[-1] == actual[-1]
                consistent += direct == [observed[-1]]
                state_num += sum(a == b for a,b in zip(actual,observed,strict=True))
                all_positions += observed == actual
            assert all_positions == traces["exact"]
            scores[name] = {"n": traces["examples"], "well_formed_trace": valid,
                            "first_exact": first, "last_exact": last,
                            "states_exact": state_num, "states_total": state_den,
                            "direct_trace_consistent": consistent,
                            "complete_exact": all_positions,
                            "final_prediction_changed_pairs": sum(a != b for a,b in zip(finals["outputs"][::2], finals["outputs"][1::2], strict=True)),
                            "trace_prediction_changed_pairs": sum(a != b for a,b in zip(traces["outputs"][::2], traces["outputs"][1::2], strict=True))}
        output.append({"seed":row["seed"], "trace_supervised":row["trace_supervised"], "scores":scores})
    return output


if __name__ == "__main__":
    root = Path(__file__).parent
    result = summarize(json.loads((root/"results.json").read_text()))
    (root/"diagnostic.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
