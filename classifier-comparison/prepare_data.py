"""Create data.csv from scikit-learn's bundled Wisconsin diagnostic dataset."""
import pandas as pd
from sklearn.datasets import load_breast_cancer

dataset = load_breast_cancer(as_frame=True)
frame = dataset.data.copy()
frame["diagnosis"] = dataset.target.map({0: "M", 1: "B"})
frame.to_csv("data.csv", index=False)
