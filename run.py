"""Run the experiment of the paper on one dataset: GINA (proposed) and the comparison models MHGCN and ANF.

  python run.py                                  # MIPS, 20% labeled, 30 repetitions, all three models
  python run.py --dataset Cora --ratio 0.1
  python run.py --models GINA --num_rep 5        # the proposed model only
  python run.py --num_rep 1 --epochs 2           # quick check

All arguments: python run.py --help (utils/args.py). Results: <output_dir>/<exp_name>/ (exp/exp_ssl.py, README).
Everything runs on the CPU.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exp.exp_ssl import run              # noqa: E402
from utils.args import build_parser     # noqa: E402


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
