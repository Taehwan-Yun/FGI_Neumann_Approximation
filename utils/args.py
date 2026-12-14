"""Command-line arguments of run.py. The defaults are the settings of the original experiment code."""
import argparse

MODELS = ["GINA", "MHGCN", "ANF"]


def build_parser():
    ap = argparse.ArgumentParser(
        description="Semi-supervised node classification on multiple graphs: GINA (proposed) and the comparison "
                    "models MHGCN and ANF. Each repetition draws a new labeled set for every class.")
    # data and protocol
    ap.add_argument("--dataset", default="MIPS", choices=["MIPS", "Cora"], help="dataset (data/README.md)")
    ap.add_argument("--data_dir", default="data", help="folder of the .mat files (relative to the repo root)")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS,
                    help="models to run (any of GINA MHGCN ANF). Leaving a model out does not change the others' "
                         "results for the same seed")
    ap.add_argument("--ratio", type=float, default=0.2,
                    help="share of the nodes that are labeled, drawn per class and repetition (stratified)")
    ap.add_argument("--num_rep", type=int, default=30, help="number of repetitions")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed of the labeled sets, MHGCN's initial weights and its edge samples")
    ap.add_argument("--mu", type=float, default=1.0, help="smoothness weight of the Gaussian field (I + mu L) f = y")
    # ANF
    ap.add_argument("--anf_alpha", type=float, default=0.5, help="ANF: weight of the P_k P_other step")
    # MHGCN
    ap.add_argument("--epochs", type=int, default=100, help="MHGCN: training epochs")
    ap.add_argument("--lr", type=float, default=0.0001, help="MHGCN: learning rate (Adam)")
    ap.add_argument("--weight_decay", type=float, default=0.0005, help="MHGCN: weight decay")
    ap.add_argument("--num_pos", type=int, default=30, help="MHGCN: edges sampled per epoch")
    ap.add_argument("--num_neg", type=int, default=30, help="MHGCN: non-edges sampled per epoch")
    ap.add_argument("--out_dim", type=int, default=200, help="MHGCN: embedding size")
    ap.add_argument("--neighbor", type=int, default=15, help="MHGCN: neighbors of the kNN graph built from the embeddings")
    ap.add_argument("--sigma", type=float, default=1.0,
                    help="MHGCN: width of the Gaussian weights exp(-d^2 / sigma) of that kNN graph")
    # output
    ap.add_argument("--output_dir", default="results", help="results root (relative to the repo root or absolute)")
    ap.add_argument("--exp_name", default=None,
                    help="results folder under --output_dir (default: <dataset>_ratio<ratio>_rep<num_rep>_seed<seed>)")
    ap.add_argument("--verbose", action="store_true", help="print MHGCN's training loss")
    return ap
