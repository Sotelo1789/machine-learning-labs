# CSCI 114 — Laboratory 3: Graph Neural Networks
# Group members:
# Mason Sotelo
# Francheska Marie D. Alzate
# Juan Anton Olpindo

import sys
import torch

torch.manual_seed(42)

# environment and package versions
print("Python version:", sys.version)
print("PyTorch version:", torch.__version__)

# Part A: Dataset and graph exploration
# A1. Economic features
countries = ["Aridia", "Borland", "Cyrenia", "Deltora", "Estovia", "Freland",
             "Galenia", "Hesperia"]
idx = {name: i for i, name in enumerate(countries)}

X = torch.tensor([
    [5.8, 3.1, 4.2, 46, 6.2],
    [5.1, 3.8, 5.0, 42, 5.7],
    [6.4, 2.7, 3.8, 51, 7.1],
    [3.2, 6.5, 7.4, 30, 3.1],
    [2.8, 7.2, 8.1, 27, 2.8],
    [4.4, 4.1, 5.6, 39, 4.9],
    [5.6, 3.0, 4.5, 48, 6.5],
    [3.5, 5.8, 6.9, 33, 3.6],
], dtype=torch.float32)

print("A1. Economic features")
print("\nMatrix X:")
print(X)
print("\nShape of X:", X.shape)

# A2. Trade network
edges = [
    ("Aridia", "Borland"), ("Aridia", "Cyrenia"), ("Aridia", "Galenia"),
    ("Borland", "Freland"), ("Borland", "Galenia"),
    ("Cyrenia", "Freland"), ("Cyrenia", "Galenia"),
    ("Deltora", "Estovia"), ("Deltora", "Freland"), ("Deltora", "Hesperia"),
    ("Estovia", "Hesperia"), ("Freland", "Galenia"), ("Freland", "Hesperia"),
]

A_full = torch.zeros((8, 8), dtype=torch.float32)

for a, b in edges:
    i, j = idx[a], idx[b] # get indices of countries in part a1
    A_full[i, j] = 1.0 # to ensure symmetry
    A_full[j, i] = 1.0  # ^^

print("\nA2. Trade network")
print("\nSymmetric adjacency matrix A_full:")
print(A_full)
print("\nShape of A_full:", A_full.shape)

print("\nA_full = A_full.T:")
print(torch.equal(A_full, A_full.T))

print("\ndiag(A_full)=0:")
print(torch.all(torch.diag(A_full) == 0))

degrees = A_full.sum(dim=1) # to compute each country's degree
print("\nCountry degrees:")
for country, degree in zip(countries, degrees):
    print(f"{country}: {int(degree.item())}")

mean_degree = degrees.mean() # mean degree
print("\nMean degree:", mean_degree.item())

# add all values in A_full then split in half bc dividing
# by 2 ensures each edge is counted once only
unique_edges = int(A_full.sum().item() / 2)
print("\nNumber of unique edges:", unique_edges)


# A3. Standardization
X_mean = X.mean(dim=0)
X_std = X.std(dim=0)
X_scaled = (X - X_mean) / X_std

print("\nA3. Standardization")
print("X_mean:", X_mean)
print("Shape of X_mean:", X_mean.shape)

print("\nX_std:", X_std)
print("Shape of X_std:", X_std.shape)

print("\nX_scaled", X_scaled)
print("Shape of X_scaled:", X_scaled.shape)



# Part B: Build and train a graph autoencoder
# B1. Withheld links and  training graph
A_train = A_full.clone()

withheld_edges = [(0, 6), (3, 7)] # Aridia-Galenia & Deltora-Hesperia, respectively

print("\nB1. Withheld links and training graph")
for i, j in withheld_edges:
    A_train[i, j] = 0
    A_train[j, i] = 0

    print("\nWithheld edges successfully removed:")
    print(f"({countries[i]}, {countries[j]}):",
        A_train[i, j] == 0 and
        A_train[j, i] == 0
    )

print("\nA_train:")
print(A_train)
print("Shape of A_train:", A_train.shape)

num_train_edges = int(A_train.sum().item() / 2)
print("\nNumber of unique training edges:", num_train_edges)


# B2. Mean-neighbor aggregation
# Adding self-loops here keeps the original training adjacency unchanged.
def aggregate(A, H):
    A_with_loops = A + torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    row_degrees = A_with_loops.sum(dim=1)

    # Isolated/zero-degree rows receive reciprocal degree 0 rather than inf.
    inverse_degrees = torch.zeros_like(row_degrees)
    nonzero = row_degrees > 0
    inverse_degrees[nonzero] = 1.0 / row_degrees[nonzero]
    D_inverse = torch.diag(inverse_degrees)

    return D_inverse @ A_with_loops @ H


print("\nB2. Mean-neighbor aggregation")
A_with_loops_check = A_train + torch.eye(A_train.shape[0], dtype=A_train.dtype)
loop_degrees = A_with_loops_check.sum(dim=1)
expected_loop_degrees = torch.tensor([3, 4, 4, 3, 3, 6, 4, 3], dtype=A_train.dtype)
aggregated_X = aggregate(A_train, X_scaled)

assert torch.equal(loop_degrees, expected_loop_degrees)
assert torch.allclose(aggregated_X[0], X_scaled[[0, 1, 2]].mean(dim=0))
assert torch.allclose(aggregated_X[1], X_scaled[[1, 0, 5, 6]].mean(dim=0))
assert aggregated_X.shape == X_scaled.shape
assert torch.all(torch.diag(A_train) == 0)
assert int(A_train.sum().item() / 2) == 11

print("Degrees with self-loops:", loop_degrees.tolist())
print("Aridia averages Aridia, Borland, Cyrenia: verified")
print("Borland averages Borland, Aridia, Freland, Galenia: verified")
print("Aggregation output shape:", aggregated_X.shape)
print("A_train diagonal remains zero:", bool(torch.all(torch.diag(A_train) == 0)))
print("A_train unique edges:", int(A_train.sum().item() / 2))


# B3. Graph encoder and graph autoencoder decoder
from torch import nn, optim


class GNNEncoder(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=8, embedding_dim=3):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, X, A):
        H = aggregate(A, X)          # [8, 5]
        H = self.linear1(H)          # [8, 8]
        H = torch.relu(H)            # [8, 8]
        H = aggregate(A, H)          # [8, 8]
        Z = self.linear2(H)          # [8, 3]
        return Z


class GraphAutoencoder(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=8, embedding_dim=3):
        super().__init__()
        self.encoder = GNNEncoder(input_dim, hidden_dim, embedding_dim)

    def forward(self, X, A):
        Z = self.encoder(X, A)
        A_reconstructed = torch.sigmoid(Z @ Z.T)
        return A_reconstructed, Z

# D2. Non-graph baseline encoder
class BaselineEncoder(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=8, embedding_dim=3):
        super().__init__()

        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, X):
        H = self.linear1(X)
        H = torch.relu(H)
        Z = self.linear2(H)

        return Z

# B4. Initialization and training
# Keep original A3 statistics for the later (no-retraining) shock experiment.
X_mean_original = X_mean.clone()
X_std_original = X_std.clone()

# Run training only when this file is executed directly.
if __name__ == "__main__":
    torch.manual_seed(42)  # immediately before model initialization
    model = GraphAutoencoder(input_dim=5, hidden_dim=8, embedding_dim=3)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    print("\nB3. Encoder and decoder checks")
    with torch.no_grad():
        reconstruction_check, embeddings_check = model(X_scaled, A_train)

    assert embeddings_check.shape == (8, 3)
    assert reconstruction_check.shape == (8, 8)
    assert torch.allclose(reconstruction_check, reconstruction_check.T)
    assert torch.isfinite(reconstruction_check).all()
    assert torch.all((reconstruction_check >= 0) & (reconstruction_check <= 1))
    print("Embeddings shape:", embeddings_check.shape)
    print("Reconstruction shape:", reconstruction_check.shape)
    print("Reconstruction symmetric: verified")
    print("Reconstruction finite and within [0, 1]: verified")

    print("\nB4. Graph autoencoder training")
    model.train()
    for epoch in range(1, 2001):
        optimizer.zero_grad()
        A_reconstructed, Z = model(X_scaled, A_train)
        loss = criterion(A_reconstructed, A_train)  # all 64 matrix entries
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(f"Epoch {epoch:4d}/2000, loss: {loss.item():.6f}")

    # The values reported below reflect the parameters AFTER the final update.
    model.eval()
    with torch.no_grad():
        A_reconstructed, Z = model(X_scaled, A_train)
        final_loss = criterion(A_reconstructed, A_train).item()


    assert Z.shape == (8, 3)
    assert A_reconstructed.shape == (8, 8)
    assert torch.allclose(A_reconstructed, A_reconstructed.T)
    assert torch.isfinite(A_reconstructed).all()
    assert torch.all((A_reconstructed >= 0) & (A_reconstructed <= 1))

    print("\nFinal loss:", final_loss)
    print("\nFinal country embeddings Z:")
    print(Z)
    print("Shape of Z:", Z.shape)
    print("\nFinal reconstructed adjacency probabilities:")
    print(A_reconstructed)
    print("Shape of A_reconstructed:", A_reconstructed.shape)


    # Part C: Pattern recognition using learned embeddings
    # C1. Hidden-link comparisons
    print("\nC1. Hidden-link comparisons")
    comparisons = [
        (("Aridia", "Galenia"), ("Aridia", "Estovia")), # A,G vs A,E
        (("Deltora", "Hesperia"), ("Deltora", "Cyrenia")), # D,H vs D,C
    ]

    for real_link, nonedge in comparisons:
        i, j = idx[real_link[0]], idx[real_link[1]] # real connection
        k, l = idx[nonedge[0]], idx[nonedge[1]] # missing or fake connection

        real_score = A_reconstructed[i, j].item() # A_reconstructed is from graph autoencoder part b above
        nonedge_score = A_reconstructed[k, l].item() # ^^

        print(f"\n{real_link[0]}-{real_link[1]}: {real_score:.4f}")
        print(f"{nonedge[0]}-{nonedge[1]}: {nonedge_score:.4f}")
        print("Hidden real link outranks non-edge:",
              "YES" if real_score > nonedge_score else "NO")
              # if this prints yes then it means the model gave a higher score to real link than non-edge

    # C2. Candidate ranking
    candidates = []

    # enumerates all unordered pairs (i,j) w/ i<j and A_train[i,j]=0 -> then appended to candidates
    for i in range(len(countries)):
        for j in range(i + 1, len(countries)):
            if A_train[i, j] == 0:
                score = A_reconstructed[i, j].item()
                candidates.append((score, i, j))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2])) # sort by score descending, then by indices ascending; deterministic rule
    # x[1] is for ascending order if there's a tie on score in -x[0],
    # x[2] is for ascending order if there's still a tie on both the previous two, it breaks tie using ascending order

    print("\nC2. Candidate ranking")
    print("Candidates:", candidates)
    print("Number of candidate pairs:", len(candidates)) # for checking; not required by sir

    print("\nTop 5:")
    for rank, (score, i, j) in enumerate(candidates[:5], start=1):
        print(f"{rank}. {countries[i]}-{countries[j]}: {score:.4f}")

    print("\nRanks of withheld real edges:")
    for wi, wj in withheld_edges: # withheld edges declared at B1
        for position, (score, i, j) in enumerate(candidates, start=1):
            if (wi, wj) == (i, j):
                print(f"{countries[wi]}-{countries[wj]}: rank {position}, score {score:.4f}")
                break

    '''

    References:
    Python. (n.d.). Sorting Techniques. https://docs.python.org/3/howto/sorting.html
    w3Schools. (n.d.). Python Lambda. https://www.w3schools.com/python/python_lambda.asp

    '''

    # C3.  Country similarity and anomaly detection
    print("\nC3.  Country similarity and anomaly detection")

    # Calculate Euclidean distances between each country
    euclidean_distances = torch.cdist(Z, Z, p=2)

    # Exclude each country from being neighbors with itself
    euclidean_distances.fill_diagonal_(float("inf"))

    print("\nNearest neighbors:")

    for i, country in enumerate(countries):
        # Find the nearest country to the country being focused on
        nearest_country = torch.argmin(euclidean_distances[i]).item()

        # Get the distance from the country to the nearest country
        nearest_country_distance = euclidean_distances[i, nearest_country].item()

        print(f"{country} : {countries[nearest_country]} (distance: {nearest_country_distance:.4f})")

    # Compute the centroid
    centroid = Z.mean(dim=0)

    # Calculate each node's Euclidean distance from the centroid
    centroid_distances = torch.norm(Z-centroid, p=2, dim=1)

    # Sort in descending error
    centroid_distances_ranking = torch.argsort(centroid_distances, descending=True)

    print("\nAnomaly ranking:")

    for rank, country in enumerate(centroid_distances_ranking.tolist()):
        print(f"{rank + 1}. {countries[country]}: {centroid_distances[country].item():.4f}")

    # Part D — Shock propagation and baseline comparison
    # D1. Controlled inflation shock

    print("\nD1. Controlled inflation shock")

    # Copy X and change Borland's inflation to 12.0
    X_shocked = X.clone()
    X_shocked[idx["Borland"], 1] = 12.0

    # Standardize using the original mean and standard deviation
    X_shocked_scaled = (X_shocked - X_mean_original) / X_std_original

    # Reuse the trained encoder
    model.eval()

    with torch.no_grad():
        Z_before = model.encoder(X_scaled, A_train)
        Z_after = model.encoder(X_shocked_scaled, A_train)

    compared_countries = ["Borland", "Aridia", "Freland", "Galenia", "Estovia"]

    print("\nShocked embeddings difference:")

    for country in compared_countries:
        i = idx[country]

        # Calculate Euclidean distance between original and shocked embeddings
        compared_distance = torch.norm(Z_after[i] - Z_before[i], p=2).item()

        print(f"{country} : {compared_distance:.4f}")

    # D2. Non-graph baseline encoder

    print("\nD2. Non-graph baseline encoder")

    torch.manual_seed(42)  # keep the untrained D2 demo independent of execution mode
    baseline_model = BaselineEncoder(input_dim=5, hidden_dim=8, embedding_dim=3)

    baseline_model.eval()

    with torch.no_grad():
        baseline_Z = baseline_model(X_scaled)

    # Verification
    print("Untrained baseline model")
    print(baseline_Z)
    print(baseline_Z.shape)
