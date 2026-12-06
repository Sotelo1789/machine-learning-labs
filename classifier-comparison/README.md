# Intro to AI · Comparing two classifiers

How differently do a decision tree and logistic regression behave on the same split? This class project uses the Wisconsin Diagnostic Breast Cancer dataset to compare classification errors. The input contains numeric measurements from digitized images of cell nuclei.

| Model | Correct out of 114 | Test accuracy | Malignant cases classified as benign |
|---|---:|---:|---:|
| Decision tree | 108 | 94.74% | 3 |
| Logistic regression | 109 | 95.61% | 4 |

On this split, logistic regression classified one more example correctly overall and missed one more malignant case. Looking at the confusion matrices changes how you read that one-point advantage. The results describe a classroom comparison on a single split.

Run `python -m pip install pandas scikit-learn`, then `python prepare_data.py` and `python run_model_evaluation.py`. The preparation script rebuilds a compatible CSV from scikit-learn’s bundled feature matrix. The original submission and report are archived privately.
