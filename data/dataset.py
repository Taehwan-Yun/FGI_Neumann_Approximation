"""Load a multi-graph dataset (.mat): the graphs, their normalized Laplacians and the class labels (data/README.md)."""
import os

import scipy.io
from scipy.sparse import csc_matrix

DATASETS = {
    "MIPS": "protein_mod_v1.mat",   # protein networks: 3,588 nodes, 5 graphs, 13 classes
    "Cora": "Cora_mod_v3.mat",      # citation networks: 2,708 nodes, 2 graphs, 7 classes
}


def load_dataset(name, data_dir):
    """Returns (W, L, y).

    W: list of the graphs' weighted adjacency matrices (csc, n x n), one per graph
    L: list of their normalized graph Laplacians (csc, n x n), stored in the .mat file
    y: labels, n x num_class array of +1 / -1 (one binary one-vs-rest task per class)
    """
    path = os.path.join(data_dir, DATASETS[name])
    mat = scipy.io.loadmat(path)
    W = [csc_matrix(W_k) for W_k in mat["W_Total"][0]]
    L = [csc_matrix(L_k) for L_k in mat["L_Total"][0]]
    y = mat["y"]
    assert len(W) == len(L) and y.shape[0] == W[0].shape[0], f"{path}: inconsistent W_Total / L_Total / y"
    return W, L, y


def describe(name, W, y):
    return (f"{name}: {W[0].shape[0]} nodes, {len(W)} graphs (nonzero entries: {', '.join(str(W_k.nnz) for W_k in W)}), "
            f"{y.shape[1]} classes")
