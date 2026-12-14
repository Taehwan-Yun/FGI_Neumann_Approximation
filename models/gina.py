"""GINA (fast Graph Integration with Neumann Approximation), the proposed model.

The graphs are combined into one Laplacian L = sum_k alpha_k L_k, and the labels are propagated on it with the
Gaussian field (models/graph_ssl.py). The graph weights alpha come in closed form from the labeled nodes only:
with T_kl = tr(L_k L_l) and s_k = n_l - y^T L_k y, both on the n_l x n_l labeled block of the Laplacians, alpha solves
the small linear system T alpha = s (one row and column per graph), and a softmax makes the weights positive and sum
to one. Only num_graph x num_graph numbers are solved for, which is what makes the integration fast.

Function names follow the original code: SGF (the closed-form graph weights), softmax, graph_integration.
"""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve


def labeled_laplacian(L, labeled):
    """the labeled x labeled block of one Laplacian"""
    return L[labeled][:, labeled]


def SGF(L, y, labeled):
    """closed-form graph weights (before the softmax) from the labeled nodes.

    L: list of the graphs' Laplacians (n x n), y: labels of all n nodes (unlabeled ones are not used),
    labeled: indices of the labeled nodes. Returns alpha, one weight per graph.
    """
    num_graph = len(L)
    y = y.copy()[labeled]
    L_labeled = [labeled_laplacian(L_k, labeled) for L_k in L]

    # T_kl = tr(L_k L_l): off-diagonal entries first, then the diagonal
    trm = np.zeros((num_graph, num_graph))
    for i in range(num_graph - 1):
        for j in range(i + 1, num_graph):
            trm[i, j] = (L_labeled[i] @ L_labeled[j]).diagonal().sum()
    trm = trm + trm.T
    for i in range(num_graph):
        trm[i, i] = (L_labeled[i] @ L_labeled[i]).diagonal().sum()
    trm = csc_matrix(trm)

    # s_k = n_l - y^T L_k y: large when the labels are smooth on graph k
    smoothness = np.zeros((num_graph, 1))
    for i in range(num_graph):
        smoothness[i] = len(labeled) - (y.T @ L_labeled[i] @ y)
    smoothness = csc_matrix(smoothness)

    return spsolve(trm, smoothness)


def softmax(alpha):
    return np.exp(alpha) / sum(np.exp(alpha))


def graph_integration(L, alpha):
    """the integrated Laplacian sum_k alpha_k L_k (csc)"""
    num_node = L[0].shape[1]
    L_integration = np.zeros((num_node, num_node))
    for i in range(len(L)):
        L_integration = L_integration + alpha[i] * L[i]
    return csc_matrix(L_integration)


def gina_weights(L, y, labeled):
    """the graph weights GINA uses: softmax of the closed-form SGF weights"""
    return softmax(SGF(L, y, labeled))
