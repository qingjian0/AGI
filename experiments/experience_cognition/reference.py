"""Reproduce the exact same-information symbolic baseline on held panels."""
import json
import random
from pathlib import Path

from agi_ai.experience_cognition import explicit_reference, sample, scramble, split_world
from experiments.experience_cognition.run import BATCH, SEEDS, STEPS, panel

OUT=Path(__file__).parent
rows=[]
for seed in SEEDS:
    held,pairs=panel(seed+6000)
    result={}
    for name,episodes in held.items():
        result[name] = {"n":len(episodes),"correct":sum(
            explicit_reference(ep.render())==ep.answer() for ep in episodes)}
    result["intervention"]={"n":len(pairs),"correct":sum(
        explicit_reference(ep.render())==ep.answer() and explicit_reference(ep.render(t))==ep.answer(t)
        for ep,t in pairs)}
    assert all(v["correct"]==v["n"] for v in result.values())
    rng=random.Random(seed+1000)
    corrupt=random.Random(seed+2000)
    worlds=set()
    changed_prompt=changed_answer=corrupted_held_hash=0
    for _ in range(STEPS):
        episodes=[sample(rng,"train",rng.choice((1,2)),rng.random()<.25,rng.random()<.2)
                  for _ in range(BATCH)]
        for ep in episodes:
            worlds.add(ep.current)
            t=scramble(ep,corrupt)
            changed_prompt+=ep.render()!=ep.render(t)
            changed_answer+=ep.answer()!=ep.answer(t)
            corrupted_held_hash+=split_world(t)=="held"
    rows.append({"seed":seed,"results":result,"training_control":{
        "distinct_current_worlds":len(worlds),"examples":STEPS*BATCH,
        "changed_prompt":changed_prompt,"changed_answer":changed_answer,
        "corrupted_held_hash":corrupted_held_hash}})
(OUT/"reference.json").write_text(json.dumps({"rows":rows},indent=2)+"\n")
print(json.dumps(rows))
