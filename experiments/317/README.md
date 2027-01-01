# Native numeric cognition benchmark (lesson 317)

See [lesson 317](../../native/course/317.md) for the mathematical hypothesis, baselines, all-world metrics, failures, and the fixed-budget final acceptance contract. [config.yaml](config.yaml) records the task settings and final gates, fixed before the last independent 200-world run. The first two datasets were exploratory/confirmation runs; the last was frozen after those, not claimed as prospective for earlier trials.

## Reproduce on ordinary CPU

From the repository root (Python 3.11+, no third-party runtime dependencies):

    PYTHONPATH=src python experiments/317/fit.py --worlds 200 --output experiments/317/runs/main
    PYTHONPATH=src python experiments/317/fit.py --worlds 200 --offset 10000 --output experiments/317/runs/confirmation
    PYTHONPATH=src python experiments/317/open_set.py
    PYTHONPATH=src python experiments/317/challenge.py
    PYTHONPATH=src python experiments/317/fit.py --worlds 200 --offset 20000 --output experiments/317/runs/final
    PYTHONPATH=src python experiments/317/challenge.py --offset 10000 --output experiments/317/runs/final

The output includes one CSV row per world × method × condition × selection policy, and JSONL candidate coordinates fitted separately for each world (truth columns for evaluation only). Paired strata reuse worlds, so do not treat all CSV rows as independent. Three 200-world fits and separate open/challenge tests on 400 worlds each; no gradient updates and no global checkpoint. Read the frozen last-run result [final_gate.json](final_gate.json). The raw files and execution logs are in [artifacts.zip](artifacts.zip), with SHA-256 checksums. The full local unit suite passed 33 tests and Ruff passed; see [validation.log](validation.log).

Hardware: AMD EPYC 9V74, Linux x86_64, Python 3.12.16, single-process free CPU. Runtime measured per run in logs; not an inference tokens/s or TTFT measurement. No GPU use. Base repo revision d0392a1685764fd0091c3d115b703bc39ab46132; [source manifest](source_manifest.json) pins newly changed source bytes (the result commit is verified by Git). All evidence relates to a restricted numerical system with explicit arithmetic family and input types. Nothing establishes general language understanding or novel operation invention.
