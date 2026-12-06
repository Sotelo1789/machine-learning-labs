"""Run the locked three-condition comparison: python run_experiment.py."""
import argparse
import copy
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch

from peft.data import prepare, digest
from peft.models import MLP, AdaptedMLP, counts, parameter_inventory
from peft.train import evaluate, fit, state_hash

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'main')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.output.exists():
        raise SystemExit('Output already exists; choose --output results/new_run to preserve recorded results.')
    if min(config['source_epochs'], config['adaptation_epochs'], config['batch_size']) < 1:
        raise ValueError('Epochs and batch size must be positive')
    torch.set_num_threads(config['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    data, manifest = prepare(ROOT / 'data', config)
    out = args.output
    out.mkdir(parents=True)
    (out / 'checkpoints').mkdir()
    # Save the protocol before training and before any test evaluation.
    protocol = {'config': config, 'device': 'cpu', 'python': sys.version,
                'platform': platform.platform(), 'processor': platform.processor(),
                'versions': {m.__name__: m.__version__ for m in (torch, np, scipy, sklearn)},
                'selection': 'maximum validation accuracy; minimum validation cross-entropy tie-break; earliest exact tie',
                'trials_per_method': 1, 'timer': 'training epochs, validation each epoch, and in-memory checkpoint selection; excludes optimizer construction, data preparation, checkpoint disk I/O and test evaluation',
                'source_files_sha256': {str(p.relative_to(ROOT)): digest(p) for p in [ROOT/'run_experiment.py', *sorted((ROOT/'peft').glob('*.py'))]}}
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'data_manifest.json', manifest)
    source = MLP(config['hidden_dim'])
    print('Training source model', flush=True)
    source_training = fit(source, data['source']['train'], data['source']['validation'],
                          config['source_epochs'], config['batch_size'], config['source_lr'], config['seed'] + 1)
    source_path = out / 'checkpoints' / 'source.pt'
    torch.save(source.state_dict(), source_path)
    # Both branches explicitly reload the exact saved checkpoint.
    full = MLP(config['hidden_dim'])
    full.load_state_dict(torch.load(source_path, weights_only=True))
    adapter_base = MLP(config['hidden_dim'])
    adapter_base.load_state_dict(torch.load(source_path, weights_only=True))
    torch.manual_seed(config['seed'] + 2)
    adapted = AdaptedMLP(adapter_base, config['bottleneck_dim'])
    before_adapter = copy.deepcopy(adapted.adapter.state_dict())
    probe = data['target']['train'][0]
    with torch.no_grad():
        initial_error = (source(probe) - adapted(probe)).abs().max().item()
    initial_hashes = [state_hash(m) for m in (source, full, adapted.base)]
    assert len(set(initial_hashes)) == 1
    assert initial_error <= 1e-7
    assert counts(adapted)['trainable'] < counts(full)['trainable']
    for name, model in [('full', full), ('adapter', adapted)]:
        print(name, parameter_inventory(model), flush=True)
    print('Training full fine-tuning branch', flush=True)
    full_training = fit(full, data['target']['train'], data['target']['validation'],
                        config['adaptation_epochs'], config['batch_size'], config['full_lr'], config['seed'] + 3)
    print('Training adapter-only branch', flush=True)
    adapter_training = fit(adapted, data['target']['train'], data['target']['validation'],
                           config['adaptation_epochs'], config['batch_size'], config['adapter_lr'], config['seed'] + 3)
    checks = {'shared_source_checkpoint': len(set(initial_hashes)) == 1,
              'initial_base_hashes': initial_hashes, 'initial_logit_max_abs_difference': initial_error,
              'base_unchanged': state_hash(adapted.base) == initial_hashes[0],
              'all_original_parameters_frozen': all(not p.requires_grad for p in adapted.base.parameters()),
              'adapter_updated': any(not torch.equal(before_adapter[k], v) for k, v in adapted.adapter.state_dict().items()),
              'full_updated': state_hash(full) != initial_hashes[0],
              'same_target_batch_order': full_training['batch_order_sha256'] == adapter_training['batch_order_sha256'],
              'optimizer_names': [n for n,p in adapted.named_parameters() if p.requires_grad]}
    assert all(checks[k] for k in ['shared_source_checkpoint', 'base_unchanged', 'all_original_parameters_frozen', 'adapter_updated', 'full_updated', 'same_target_batch_order'])
    torch.save(full.state_dict(), out/'checkpoints'/'full.pt')
    torch.save(adapted.state_dict(), out/'checkpoints'/'adapter.pt')
    # Lock every selected model before opening the test evaluation stage.
    write_json(out/'selection_lock.json', {'config': config, 'source_epoch': source_training['selected_epoch'],
        'full_epoch': full_training['selected_epoch'], 'adapter_epoch': adapter_training['selected_epoch'],
        'checkpoint_sha256': {p.name: digest(p) for p in sorted((out/'checkpoints').glob('*.pt'))}})
    source.requires_grad_(False)
    records = {}
    for name, model, training in [('source_only', source, None), ('full', full, full_training), ('adapter', adapted, adapter_training)]:
        records[name] = {'parameters': counts(model), 'inventory': parameter_inventory(model),
                         'target_validation': evaluate(model, data['target']['validation']),
                         'target_test': evaluate(model, data['target']['test']), 'training': training}
    result = {'source_training': source_training, 'source_test': evaluate(source, data['source']['test']),
              'conditions': records, 'checks': checks,
              'parameter_reduction_percent': 100*(1-counts(adapted)['trainable']/counts(full)['trainable'])}
    write_json(out/'results.json', result)
    for name, r in records.items():
        print(f"{name}: accuracy={r['target_test']['accuracy']:.4f}, params={r['parameters']}", flush=True)
    print(f'Results saved to {out}', flush=True)


if __name__ == '__main__':
    main()
