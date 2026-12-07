"""Refit the published portfolio experiment on CPU and report bag-level predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from chromatin.dataset import make_bags, match_graphs, read_dataset, split_traces, training_partitions
from chromatin.training import ensemble_logits, fit_model, select_cutoff


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/hafner2023")
    parser.add_argument("--hold-out-run", type=int, choices=(1, 2, 3),
                        help="Reproduce the development transfer fold for this acquisition run.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    labels, runs, coordinates = read_dataset(args.data_dir)
    train, validation, test = split_traces(labels, runs)
    parts = training_partitions(train, labels, runs)
    evaluations = {"validation": validation, "test": test}
    if args.hold_out_run:
        run = args.hold_out_run
        parts = [part[runs[part] != run] for part in parts]
        development = np.r_[train, validation]
        evaluations = {f"held_out_run_{run}": development[runs[development] == run]}
    print("Matching traces separately in fit, epoch-selection and calibration data.", flush=True)
    fit, stop, calibration = [match_graphs(ix, labels, runs, coordinates) for ix in parts]
    models = [fit_model(seed, fit, stop, labels) for seed in (11, 22, 33)]
    pairs, pair_runs, graphs = calibration
    bags = make_bags(pairs, pair_runs, 10, 224).reshape(-1, 10)
    trace_logits = ensemble_logits(models, graphs, len(labels))
    cutoff = select_cutoff(labels[bags[:, 0]], trace_logits[bags].mean(1))
    reference = json.loads((ROOT / "results/reference.json").read_text())
    for split, indices in evaluations.items():
        pairs, pair_runs, graphs = match_graphs(indices, labels, runs, coordinates)
        trace_logits = ensemble_logits(models, graphs, len(labels))
        sizes = (50,) if args.hold_out_run else range(10, 101, 10)
        for size in sizes:
            bags = make_bags(pairs, pair_runs, size, 225).reshape(-1, size)
            truth = labels[bags[:, 0]]
            scores = trace_logits[bags].mean(1)
            correct = int(np.sum((scores >= cutoff) == truth))
            auc = roc_auc_score(truth, scores)
            archived = (reference["leave_one_run_out_development_50"][str(args.hold_out_run)]
                        if args.hold_out_run else reference[split][str(size)])
            print(f"{split:16s} {size:3} traces  {correct}/{len(truth)}  AUROC {auc:.4f}"
                  f"   (archived {archived['correct']}/{archived['bags']}, {archived['auroc']:.4f})")
    print(f"Calibration cutoff, logit scale: {cutoff:.8f}")


if __name__ == "__main__":
    main()
