# Adapter-only adaptation for rotated handwritten digits

This project compares source-only evaluation, full fine-tuning, and residual bottleneck adaptation after a controlled 15° counterclockwise rotation of 8×8 handwritten digits. The report uses the recorded baseline in `results/main/`.

Team project by Mason Sotelo, Francheska Marie D. Alzate and Juan Anton Olpindo. On rotated digits, full fine-tuning reached 95.33% accuracy with 4,810 trainable parameters. Adapter training reached 92.38% with 580 trainable parameters.

## Setup and verification

From the extracted `source_code` directory, use Python 3.12 and run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify_results.py
python demo.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. The first data-dependent command downloads the [official UCI Optical Recognition of Handwritten Digits archive](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), cited as [Alpaydin and Kaynak, 1998](https://doi.org/10.24432/C50P49). The archive is cached locally under `data/`. An internet connection is needed for that first download.

The verifier checks the dataset hash, split IDs, selected checkpoint hashes, frozen base weights, parameter counts, and all saved predictions and metrics. The demo uses the included checkpoints.

## Repeat training

```sh
python run_experiment.py --output results/reproduction
python analyze_results.py --run results/reproduction
python verify_results.py --run results/reproduction
```

`run_experiment.py` trains the original MLP, evaluates the source-only model, and trains both adaptation branches from the same saved source checkpoint. It selects checkpoints by validation accuracy, then validation loss and earliest epoch, before final test evaluation. It refuses to overwrite a run directory. Compare the new `comparison.csv` to the recorded baseline. Fresh training and timing can vary across software builds and machines.

`config.json` contains seed 42, data and rotation settings, architecture, and optimizer settings. We retained the official 1,797-example test set and split the official training data into 3,249 training and 574 validation examples. The original and rotated versions of each example stay in the same split. Both adaptation branches have a 60-epoch budget, batch size 64, and matched batches. Only the 580 adapter parameters train in the adapter branch.

## Recorded evidence

- `peft/` contains data preparation, model definitions, and training and evaluation routines.
- `results/main/comparison.csv` provides accuracy, macro-F1, parameter counts, and timings.
- `results/main/protocol.json` and `data_manifest.json` record the seed, settings, environment, archive hash, and split IDs. `selection_lock.json` records the selected epochs and checkpoint hashes.
- `results/main/results.json` contains epoch histories, inventories, predictions, confusion matrices, and fairness checks. The same folder contains the run log, verification receipt, figures, and trained model weights.

