"""MHGCN (comparison model): Multiplex Heterogeneous Graph Convolutional Network (Yu et al., KDD 2022).

MHGCN learns node embeddings without labels: the graphs are merged with trainable weights, a two-layer GCN runs on
the merged graph, and the embeddings are trained to score sampled edges high and sampled non-edges low. The
experiment then builds a kNN graph from the embeddings (models/graph_ssl.py, graph_construct) and propagates the
labels on it like the other models.

As in the original code: the node features are the identity matrix, the embedding is the mean of the two GCN layers'
outputs, each epoch samples num_pos edges and num_neg non-edges, and a new Adam optimizer is created at every epoch.
"""
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix


class GraphConvolution(nn.Module):
    """Simple GCN layer, similar to https://arxiv.org/abs/1609.02907"""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input.float(), self.weight)
        output = torch.mm(adj, support)
        if self.bias is not None:
            return output + self.bias
        return output


def coo_to_tensor(A):
    """scipy coo_matrix -> torch sparse float32 tensor"""
    indices = torch.LongTensor(np.vstack((A.row, A.col)))
    values = torch.tensor(A.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, torch.Size(A.shape), check_invariants=False)


def adj_matrix_weight_merge(A, adj_weight):
    """multiplex relation aggregation: sum_k w_k A_k, symmetrized (the merged matrix plus its transpose)"""
    A_t = torch.stack([coo_to_tensor(A_k.tocoo()) for A_k in A], dim=2).to_dense()
    temp = torch.matmul(A_t, adj_weight)
    temp = torch.squeeze(temp, 2)
    return temp + temp.transpose(0, 1)


class MHGCN(nn.Module):
    def __init__(self, nfeat, out, num_graph):
        super().__init__()
        # multilayer graph convolution
        self.gc1 = GraphConvolution(nfeat, out)
        self.gc2 = GraphConvolution(out, out)
        # trainable weights of the adjacency matrix aggregation, one per graph
        self.weight_b = nn.Parameter(torch.FloatTensor(num_graph, 1), requires_grad=True)
        nn.init.uniform_(self.weight_b, a=0, b=0.1)

    def forward(self, feature, A):
        final_A = adj_matrix_weight_merge(A, self.weight_b)
        U1 = self.gc1(feature, final_A)     # output of the single-layer GCN
        U2 = self.gc2(U1, final_A)          # output of the two-layer GCN
        return (U1 + U2) / 2                # average pooling


def edge_samples(A):
    """the populations the edges are sampled from: (true_edges, false_edges), lists of (row, col) pairs.

    For each graph, its edges go to true_edges and all other off-diagonal pairs to false_edges, so pairs that are edges
    of several graphs appear several times. Built exactly as in the original code (sets of pairs, extended in graph
    order), so that the same seed samples the same pairs. false_edges holds about num_graph x n^2 pairs, which takes a
    few GB of memory for MIPS.
    """
    num_node = A[0].shape[0]
    true_edges, false_edges = [], []
    A_full = coo_matrix(np.ones((num_node, num_node)) - np.eye(num_node))
    all_possible_pairs = set(zip(A_full.row, A_full.col))
    for A_k in A:
        positive_pairs = set(zip(A_k.row, A_k.col))
        true_edges.extend(positive_pairs)
        false_edges.extend(all_possible_pairs - positive_pairs)
    return true_edges, false_edges


def train_mhgcn(feature, A, true_edges, false_edges, out=200, epochs=100, lr=0.0001, weight_decay=0.0005,
                num_pos=30, num_neg=30, verbose=False):
    """train MHGCN on the graphs A (list of coo matrices) and return the model"""
    model = MHGCN(nfeat=feature.shape[1], out=out, num_graph=len(A))
    for epoch in range(1, epochs + 1):
        # a new optimizer every epoch, as in the original code (so Adam's moment estimates restart each epoch)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        emb = model(feature, A)

        pos_samples = random.sample(true_edges, k=num_pos)
        neg_samples = random.sample(false_edges, k=num_neg)
        # rows picked one pair at a time in this order, as in the original code (the order in which autograd sums the
        # gradients of a node picked more than once, so it is kept for identical results)
        emb_true_first, emb_true_second, emb_false_first, emb_false_second = [], [], [], []
        for edge in pos_samples:
            emb_true_first.append(emb[int(edge[0])])
            emb_true_second.append(emb[int(edge[1])])
        for edge in neg_samples:
            emb_false_first.append(emb[int(edge[0])])
            emb_false_second.append(emb[int(edge[1])])
        emb_true_first = torch.cat(emb_true_first).reshape(-1, out)
        emb_true_second = torch.cat(emb_true_second).reshape(-1, out)
        emb_false_first = torch.cat(emb_false_first).reshape(-1, out)
        emb_false_second = torch.cat(emb_false_second).reshape(-1, out)

        pos_out = torch.diag(emb_true_first @ emb_true_second.T)
        neg_out = torch.diag(-(emb_false_first @ emb_false_second.T))
        loss = -torch.mean(F.logsigmoid(pos_out) + F.logsigmoid(neg_out))

        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"    MHGCN epoch {epoch:3d}/{epochs}  loss {loss.item():.4f}")
    return model


def mhgcn_embedding(model, feature, A):
    model.eval()
    with torch.no_grad():
        return model(feature, A).numpy()
