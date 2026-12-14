"""Result tables: one row per repetition (1, 2, ...), one column per class (or a single column), then Avg and Std rows."""
import json
import os

import pandas as pd


def new_table(num_rep, columns):
    return pd.DataFrame(index=range(1, num_rep + 1), columns=columns, dtype=float)


def with_summary(table, done):
    """the first `done` repetitions plus an Avg row and a Std row.

    Std is the population standard deviation (ddof=0) over the repetitions, the value the original code reported
    (it took the sample std after appending the Avg row, which equals ddof=0).
    """
    t = table.iloc[:done].copy()
    t.loc["Avg"] = t.iloc[:done].mean()
    t.loc["Std"] = t.iloc[:done].std(ddof=0)
    return t


def save_tables(out_dir, tables, done):
    """write every table as <name>.csv (rewritten after each repetition, so a stopped run keeps what it finished)"""
    os.makedirs(out_dir, exist_ok=True)
    for name, table in tables.items():
        with_summary(table, done).to_csv(os.path.join(out_dir, f"{name}.csv"))


def save_config(out_dir, args, info):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), **info}, f, indent=2)


def print_summary(tables, models, done):
    print(f"\nAUC over {done} repetition(s): mean over classes of the per-class Avg (Std)")
    for m in models:
        t = with_summary(tables[f"AUC_{m}"], done)
        print(f"  {m:6s} {t.loc['Avg'].mean():.4f} ({t.loc['Std'].mean():.4f})")
