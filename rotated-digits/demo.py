"""Brief defense demo: inspect a saved adapter and show target predictions."""
import json
from pathlib import Path
import torch
from peft.data import prepare
from peft.models import MLP, AdaptedMLP, parameter_inventory
from peft.train import state_hash

root=Path(__file__).resolve().parent
run=root/'results'/'main'
config=json.loads((run/'protocol.json').read_text())['config']
torch.set_num_threads(1)
source=MLP(config['hidden_dim'])
source.load_state_dict(torch.load(run/'checkpoints'/'source.pt',weights_only=True))
model=AdaptedMLP(source,config['bottleneck_dim'])
data,_=prepare(root/'data',config)
x,y=data['target']['test']
with torch.no_grad():
    print('Before adaptation, maximum logit difference:',(source(x)-model(x)).abs().max().item())
model.load_state_dict(torch.load(run/'checkpoints'/'adapter.pt',weights_only=True))
print('After adaptation, frozen base identical:',state_hash(source)==state_hash(model.base))
for row in parameter_inventory(model):print(row)
with torch.no_grad():
    print('First 12 target test labels:     ',y[:12].tolist())
    print('Source-only predictions:        ',source(x[:12]).argmax(1).tolist())
    print('Adapter-only predictions:       ',model(x[:12]).argmax(1).tolist())
