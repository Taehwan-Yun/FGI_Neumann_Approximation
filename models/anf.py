"""ANF (comparison model): Affinity Network Fusion (Ma and Zhang, Methods 2018).

Each graph (with self-loops added) is turned into a transition matrix P_k = D_k^-1 W_k. Every P_k takes one step of
random walk across the average of the other graphs (alpha P_k P_other + (1 - alpha) P_other P_k), and the results are
averaged into one fused graph. The experiment propagates the labels on its normalized Laplacian.
"""
import numpy as np
from scipy.sparse import csc_matrix


def degree_matrix(A):
    return np.diag(A.sum(axis=1))


def normalized_weight_matrix(W, normalization=False):
    """transition matrix D^-1 W. normalization=True: without self-loops, halved, with 1/2 on the diagonal"""
    if normalization:
        W = W.copy()
        np.fill_diagonal(W, 0)
        D = degree_matrix(W)
        P = (np.linalg.inv(D) @ W) / 2
        np.fill_diagonal(P, 1 / 2)
    else:
        D = degree_matrix(W)
        P = np.linalg.inv(D) @ W
    return csc_matrix(P)


def Affinity_Network_Fusion(S_li, alpha):
    """fused affinity matrix (dense, n x n) of the graphs S_li (list of sparse n x n matrices)"""
    num_graph = len(S_li)
    num_node = S_li[0].shape[0]

    W_total = [normalized_weight_matrix(S.toarray() + np.eye(num_node)) for S in S_li]

    W_sum = np.zeros((num_node, num_node))
    for W in W_total:
        W_sum = W_sum + W

    W_new = []
    for W in W_total:
        W_other = (W_sum - W) / (num_graph - 1)
        W_new.append(alpha * W @ W_other + (1 - alpha) * W_other @ W)

    W_new_sum = np.zeros((num_node, num_node))
    for W in W_new:
        W_new_sum = W_new_sum + W

    return W_new_sum / num_graph
