"""Graph-based semi-supervised learning shared by all models, and the kNN graph built from MHGCN embeddings."""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import spsolve
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import kneighbors_graph


def graph_SSL(L, y, mu=1):
    """Gaussian field label propagation: f = (I + mu L)^-1 y.

    L: graph Laplacian (n x n), y: +1 / -1 on the labeled nodes and 0 on the unlabeled ones.
    Returns the score f of every node.
    """
    I = csc_matrix(np.eye(len(y)))
    return spsolve((I + mu * L), y)


def graph_construct(data, sigma=1, neighbor=15):
    """normalized Laplacian of a symmetric kNN graph with Gaussian weights exp(-d^2 / sigma) on the rows of data"""
    dist = pairwise_distances(data, metric="euclidean")
    W_temp = np.exp(-(dist ** 2) / sigma)

    A = kneighbors_graph(data, neighbor, mode="connectivity", include_self=True)
    A = 0.5 * (A + A.T)
    A = A.toarray()
    W = W_temp * A
    return laplacian(W, normed=True)
