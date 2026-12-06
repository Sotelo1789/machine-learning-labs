# Pattern Recognition and Intro to AI

| Experiment | What to look for |
|---|---|
| [Disaster triage](supervised-classification.ipynb) | A gated network and a baseline classify synthetic emergency reports into three response levels. |
| [Irrigation forecasting](supervised-regression.ipynb) | A snapshot regressor and a temporal model use different amounts of history to forecast water demand. |
| [Corpus vectorization](corpus-vectorization.ipynb) | Follow a sentence through normalization, tokenization, vocabulary construction, and vectorization. |
| [Text processor](text-processor.ipynb) | Inspect how a vocabulary maps words to IDs and embeddings on a small local corpus. |
| [Rotated handwritten digits](rotated-digits) | Compare full fine-tuning with a 580-parameter residual adapter on a controlled 15° rotation. |
| [Trade graph embeddings](trade-graph) | Trace an input change through two rounds of graph aggregation. |
| [Intro to AI classifier comparison](classifier-comparison) | Compare a decision tree and logistic regression on the Wisconsin diagnostic breast cancer dataset using a fixed train/test split. |

## Run

Install `jupyterlab torch scikit-learn numpy pandas matplotlib` in a Python environment. Launch `jupyter lab` from this directory and run a notebook from the top. The two supervised learning notebooks fetch their synthetic datasets from the course data host.

For the classifier comparison, change into `classifier-comparison/`, run `python prepare_data.py`, then `python run_model_evaluation.py`. The preparation script uses scikit-learn's bundled copy of the [Wisconsin Diagnostic Breast Cancer dataset](https://doi.org/10.24432/C5DW2B).
