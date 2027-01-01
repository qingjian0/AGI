From repository root with the train extra installed

    python experiments/retention/run.py
    python experiments/retention/compare.py
    python -m agi_ai.train --routing --replay-budget 4096 --retention diverse --seeds 1

The first command freezes routing seed zero and changes only episodic memory. Start with 19,518 windows, retain 4,096, then merge only these survivors with 7,227 raw_numeric windows and select 4,096 again. Three selection seeds use a separate second-stage shuffle. The last command exercises single-stage training integration. No neural weight updates in the two-stage comparison.

All policies store 36,864 record bytes excluding Python overhead, temporary counters, short-context read caches and shared model weights. Random samples from the current pool, frequency prioritizes common exact records, diverse shuffles distinct records before allowing duplicates, gain estimates leave-one-out suffix log lift over marginal frequency with a repeat penalty. Equal persistent payload does not imply equal training cost.

Each result triple contains target count, correct count and bits per byte. Old uses evidence_calibration, related uses test_raw_numeric, other uses test_compact and test_routing. Same-repository overlap and test conventions may aid predictions. The old score measures distribution retention, not neural forgetting. No semantic transfer claim.
