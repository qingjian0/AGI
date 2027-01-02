"""Replay seed 0 from raw float32 arrays, without pickle."""
import base64
import json
from pathlib import Path
import torch
import span_copy as sc

torch.set_num_threads(1)
net = sc.Pointer()
raw = json.loads(Path('span-state.json').read_text())
state = {k:torch.frombuffer(bytearray(base64.b64decode(raw[k])),dtype=torch.float32).view_as(t)
         for k,t in net.state_dict().items()}
net.load_state_dict(state)
sc.DATA = sc.prepare()
assert sc.evaluate(net)==json.loads(Path('span-copy.json').read_text())['runs'][0]
print('seed 0 replay passed')
