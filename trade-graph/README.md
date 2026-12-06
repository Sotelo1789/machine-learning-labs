# How far does an input change travel in a graph?

Mason Sotelo, Francheska Marie D. Alzate, and Juan Anton Olpindo built a graph neural network using eight fictional economies and their trade relationships. The network aggregates node features across trade links to learn an embedding for each economy.

After training, we changed Borland’s inflation input and ran the same encoder again. Nearby nodes changed. Estovia, three hops away, retained its representation because the encoder uses two aggregation layers.

Run `python -m pip install torch` and `python trade_graph.py` from this directory to reproduce the graph checks, training, and perturbation analysis. The script contains the complete synthetic dataset.
