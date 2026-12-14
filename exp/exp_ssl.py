"""The experiment: one-vs-rest semi-supervised node classification on every class, repeated num_rep times.

Each repetition first trains MHGCN (unsupervised, once for all classes), then for every class draws a stratified
labeled set (--ratio of the nodes), hides the other labels (y = 0) and scores the hidden nodes with each model:
  GINA   labels propagated on the integrated Laplacian sum_k alpha_k L_k, alpha from the labeled nodes (models/gina.py)
  MHGCN  labels propagated on a kNN graph of the MHGCN embeddings (models/mhgcn.py)
  ANF    labels propagated on the ANF fused graph, computed once before the repetitions (models/anf.py)
All three use the same Gaussian field (models/graph_ssl.py) and the same labeled sets. The metric is the AUC on the
unlabeled nodes. Times: GINA the graph weights per class, MHGCN training plus kNN graph per repetition, ANF the fusion.
"""
import os
import random
import time

import numpy as np
import torch
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import laplacian
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split

from data.dataset import describe, load_dataset
from models.anf import Affinity_Network_Fusion
from models.gina import gina_weights, graph_integration
from models.graph_ssl import graph_construct, graph_SSL
from models.mhgcn import edge_samples, mhgcn_embedding, train_mhgcn
from utils.results import new_table, print_summary, save_config, save_tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def set_seed(seed):
    """the three random sources of the experiment: random (MHGCN edge samples), numpy (labeled sets), torch (MHGCN)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def auc_score(y_real, y_pred):
    fpr, tpr, _ = roc_curve(y_real, y_pred, pos_label=1)
    return auc(fpr, tpr)


def run(args):
    models = [m for m in ["GINA", "MHGCN", "ANF"] if m in args.models]
    exp_name = args.exp_name or f"{args.dataset}_ratio{args.ratio:g}_rep{args.num_rep}_seed{args.seed}"
    out_dir = os.path.join(_path(args.output_dir), exp_name)
    set_seed(args.seed)

    W, L, label = load_dataset(args.dataset, _path(args.data_dir))
    num_node, num_class = label.shape
    print(describe(args.dataset, W, label))
    print(f"models {' '.join(models)}, labeled ratio {args.ratio:g}, {args.num_rep} repetitions, seed {args.seed}")
    print(f"results -> {out_dir}")
    save_config(out_dir, args, {"num_node": num_node, "num_graph": len(W), "num_class": num_class})

    classes = list(range(num_class))
    tables = {f"AUC_{m}": new_table(args.num_rep, classes) for m in models}
    if "GINA" in models:
        tables["Time_GINA"] = new_table(args.num_rep, classes)
        tables.update({f"alpha_GINA_graph{k}": new_table(args.num_rep, classes) for k in range(len(L))})
    if "MHGCN" in models:
        tables["Time_MHGCN"] = new_table(args.num_rep, ["seconds"])
    if "ANF" in models:
        tables["Time_ANF"] = new_table(1, ["seconds"])

    if "ANF" in models:                                   # one fused graph for all repetitions and classes
        start = time.time()
        W_ANF = Affinity_Network_Fusion(W, args.anf_alpha)
        tables["Time_ANF"].iloc[0, 0] = time.time() - start
        L_ANF = csc_matrix(laplacian(W_ANF, normed=True))
        del W_ANF
        print(f"ANF fused graph: {tables['Time_ANF'].iloc[0, 0]:.2f}s")

    if "MHGCN" in models:
        A = [W_k.tocoo() for W_k in W]
        feature = torch.eye(num_node)                      # featureless: identity node features
        true_edges, false_edges = edge_samples(A)
    del W

    for i in range(args.num_rep):
        print(f"\n[repetition {i + 1}/{args.num_rep}]")
        if "MHGCN" in models:
            start = time.time()
            mhgcn = train_mhgcn(feature, A, true_edges, false_edges, out=args.out_dim, epochs=args.epochs, lr=args.lr,
                                weight_decay=args.weight_decay, num_pos=args.num_pos, num_neg=args.num_neg,
                                verbose=args.verbose)
            H = mhgcn_embedding(mhgcn, feature, A)
            L_MHGCN = csc_matrix(graph_construct(data=H, sigma=args.sigma, neighbor=args.neighbor))
            tables["Time_MHGCN"].iloc[i, 0] = time.time() - start
            print(f"  MHGCN trained: {tables['Time_MHGCN'].iloc[i, 0]:.1f}s")

        for j in range(num_class):
            target = label[:, j]
            y = target.copy()
            labeled, unlabeled = train_test_split(range(len(y)), train_size=args.ratio, shuffle=True, stratify=y)
            y[unlabeled] = 0
            y_real = target[unlabeled]

            if "GINA" in models:
                start = time.time()
                alpha = gina_weights(L, y, labeled)
                tables["Time_GINA"].iloc[i, j] = time.time() - start
                for k, a in enumerate(alpha):
                    tables[f"alpha_GINA_graph{k}"].iloc[i, j] = a
                f = graph_SSL(graph_integration(L, alpha), y, mu=args.mu)
                tables["AUC_GINA"].iloc[i, j] = auc_score(y_real, f[unlabeled])
            if "MHGCN" in models:
                f = graph_SSL(L_MHGCN, y, mu=args.mu)
                tables["AUC_MHGCN"].iloc[i, j] = auc_score(y_real, f[unlabeled])
            if "ANF" in models:
                f = graph_SSL(L_ANF, y, mu=args.mu)
                tables["AUC_ANF"].iloc[i, j] = auc_score(y_real, f[unlabeled])

        print("  AUC (mean over classes): " + ", ".join(f"{m} {tables[f'AUC_{m}'].iloc[i].mean():.4f}" for m in models))
        save_tables(out_dir, tables, done=i + 1)

    print_summary(tables, models, args.num_rep)
    return tables
