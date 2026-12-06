"""Independently reload saved checkpoints and verify reported predictions and counts."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from peft.data import prepare, digest
from peft.models import MLP, AdaptedMLP, counts
from peft.train import evaluate, state_hash

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'results'/'main')
    run=parser.parse_args().run
    result=json.loads((run/'results.json').read_text())
    protocol=json.loads((run/'protocol.json').read_text())
    config=protocol['config'];torch.set_num_threads(config['cpu_threads'])
    lock=json.loads((run/'selection_lock.json').read_text())
    data,manifest=prepare(ROOT/'data',config)
    recorded=json.loads((run/'data_manifest.json').read_text())
    assert manifest==recorded,'Dataset or splits changed'
    assert set(manifest['split_ids']['train']).isdisjoint(manifest['split_ids']['validation'])
    for name,sha in lock['checkpoint_sha256'].items():
        assert digest(run/'checkpoints'/name)==sha,'Checkpoint changed after selection'
    source=MLP(config['hidden_dim'])
    source.load_state_dict(torch.load(run/'checkpoints'/'source.pt',weights_only=True))
    full=MLP(config['hidden_dim'])
    full.load_state_dict(torch.load(run/'checkpoints'/'full.pt',weights_only=True))
    adapted=AdaptedMLP(source,config['bottleneck_dim'])
    adapted.load_state_dict(torch.load(run/'checkpoints'/'adapter.pt',weights_only=True))
    source.requires_grad_(False)
    assert state_hash(source)==state_hash(adapted.base),'Frozen base differs'
    for name,model in [('source_only',source),('full',full),('adapter',adapted)]:
        actual=evaluate(model,data['target']['test']);saved=result['conditions'][name]
        for key in ['labels','predictions','confusion_matrix']:
            assert actual[key]==saved['target_test'][key],f'{name}: {key} mismatch'
        for key in ['accuracy','macro_f1','loss']:
            np.testing.assert_allclose(actual[key],saved['target_test'][key],rtol=1e-6)
        assert counts(model)==saved['parameters']
    assert evaluate(source,data['source']['test'])['predictions']==result['source_test']['predictions']
    receipt={'passed':True,'verified':['dataset hash and split IDs','disjoint train/validation IDs',
        'selected checkpoint file hashes','frozen base exact equality','all target predictions',
        'all confusion matrices','accuracy and macro-F1','parameter counts','source test predictions']}
    (run/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
