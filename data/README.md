# Datasets

Each `.mat` file holds several graphs on the same nodes and the class labels:

| key | content |
|---|---|
| `W_Total` | 1 x K cell of the graphs' weighted adjacency matrices (n x n, symmetric) |
| `L_Total` | 1 x K cell of their normalized graph Laplacians (n x n) |
| `y` | n x C labels, +1 / -1 per class (each class is one binary one-vs-rest task) |

| `--dataset` | file | domain | nodes (n) | graphs (K) | classes (C) |
|---|---|---|---|---|---|
| MIPS | `protein_mod_v1.mat` | protein networks | 3,588 | 5 | 13 (multi-label: a protein can have several) |
| Cora | `Cora_mod_v3.mat` | citation networks | 2,708 | 2 (citation links, and a weighted graph) | 7 (one class per paper) |

`data/dataset.py` reads them (`load_dataset`).
