# GINA: fast Graph Integration with Neumann Approximation

## Paper
This is the code for the Pattern Recognition paper:
[Extremely fast graph integration for semi-supervised learning via Gaussian fields with Neumann approximation](https://doi.org/10.1016/j.patcog.2025.111495)

We only provide experimental code for some datasets (MIPS, Cora) and comparison models (MHGCN, ANF).

The figure below is a conceptual diagram of the proposed model.

![Image](https://github.com/user-attachments/assets/8618b9ac-be63-4c22-bf95-1741dd11b566)

## Citation
Please cite our paper if you use the code:
```
@article{yun2025extremely,
  title={Extremely fast graph integration for semi-supervised learning via Gaussian fields with Neumann approximation},
  author={Yun, Taehwan and Kim, Myung Jun and Shin, Hyunjung},
  journal={Pattern Recognition},
  volume={164},
  pages={111495},
  year={2025},
  publisher={Elsevier}
}
```

## Overview
The task is semi-supervised node classification on several graphs over the same nodes. Every model predicts the
unlabeled nodes with the same Gaussian field label propagation, `f = (I + mu L)^-1 y`, and differs only in the graph
Laplacian `L` it uses:

- **GINA** (proposed): `L = sum_k alpha_k L_k`. The graph weights `alpha` are computed in closed form from the labeled
  nodes, so the integration only solves a linear system with one unknown per graph (`models/gina.py`).
- **MHGCN** (comparison): node embeddings from a multiplex graph convolutional network trained on the graphs without
  labels, then a kNN graph of the embeddings (`models/mhgcn.py`).
- **ANF** (comparison): one fused graph from Affinity Network Fusion (`models/anf.py`).

Each class is a one-vs-rest task. In every repetition, a stratified share of the nodes (`--ratio`, 20% by default) is
labeled for each class, and the models are scored by AUC on the remaining nodes.

## Directory structure
```
GINA/
├── run.py              entry point (python run.py --help)
├── requirements.txt
├── data/               dataset.py (loading), protein_mod_v1.mat (MIPS), Cora_mod_v3.mat (Cora), README.md
├── models/             gina.py (GINA, proposed), mhgcn.py (MHGCN), anf.py (ANF),
│                       graph_ssl.py (Gaussian field label propagation, kNN graph)
├── exp/                exp_ssl.py (repetitions, labeled sets, AUC and timing)
├── utils/              args.py (arguments), results.py (result tables)
└── results/            outputs (not tracked by git)
```

## Installation
```bash
conda create -n gina python=3.11
conda activate gina
pip install -r requirements.txt
```
Everything runs on the CPU. The code was tested with Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.9,
pandas 3.1 and torch 2.15.

## Usage
Run from the repository root:
```bash
python run.py                                  # MIPS, 20% labeled, 30 repetitions, GINA + MHGCN + ANF
python run.py --dataset Cora                   # Cora
python run.py --ratio 0.1 --seed 1             # 10% labeled, another seed
python run.py --models GINA                    # the proposed model only (a few minutes on MIPS)
python run.py --num_rep 1 --epochs 2           # quick check
```
The defaults are the settings of the experiments: `mu = 1`, ANF `alpha = 0.5`, and for MHGCN 100 epochs, Adam with
learning rate 1e-4 and weight decay 5e-4, 30 edges and 30 non-edges sampled per epoch, 200-dimensional embeddings,
and a 15-nearest-neighbor graph with Gaussian weights (`sigma = 1`). All arguments: `python run.py --help`.

On MIPS with 4 CPU cores, the default run takes about 30 to 40 minutes, most of it MHGCN training (about one minute
per repetition). MHGCN samples its non-edges from a list of all node pairs, which takes about 4 GB of memory on MIPS.
Leaving it out (`--models GINA ANF`) does not change the other models' results for the same seed.

## Outputs
`results/<dataset>_ratio<ratio>_rep<num_rep>_seed<seed>/` (`--output_dir`, `--exp_name`):

| file | content |
|---|---|
| `AUC_<model>.csv` | AUC per repetition (rows 1, 2, ...) and class (columns), then `Avg` and `Std` rows |
| `Time_GINA.csv` | seconds to compute GINA's graph weights, per repetition and class |
| `Time_MHGCN.csv` | seconds to train MHGCN and build its kNN graph, per repetition |
| `Time_ANF.csv` | seconds of the ANF fusion (once) |
| `alpha_GINA_graph<k>.csv` | GINA's weight of graph `k`, per repetition and class |
| `config.json` | the arguments and the dataset size |

`Std` is the standard deviation over the repetitions with `ddof=0`. The tables are rewritten after every repetition.

## Reproducibility
The code was reorganized from a single script (`code/main.py`, see the git history) into the modules above without
changing any computation: with the same seed, the restructured code gives the same AUC for GINA, MHGCN and ANF and the
same GINA graph weights as the original script, to the last bit (checked on MIPS and Cora). The original code called
the proposed model FGI. The original script did not fix a random seed; `--seed` (default 0) now makes every run
repeatable. Two things were generalized: MHGCN takes the number of graphs from the dataset (the script had five, for
MIPS), and ANF, commented out in the script, runs by default.

## Reference
- Yu, Pengyang, et al. "Multiplex heterogeneous graph convolutional network." Proceedings of the 28th ACM SIGKDD
  Conference on Knowledge Discovery and Data Mining. 2022.
- Ma, Tianle, and Aidong Zhang. "Affinity network fusion and semi-supervised learning for cancer patient clustering."
  Methods 145 (2018): 16-24.
