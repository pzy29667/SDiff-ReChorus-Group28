"""Reload saved S-Diff weights, audit the projection and recompute per-row ranks."""
import argparse
import json
import os
from pathlib import Path
import re
import hashlib
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1" if key == "OPENBLAS_NUM_THREADS" else "2"

import numpy as np
import scipy.sparse as sp
import torch

from prepare import ROOT, DATA, MOVIES, GROCERY, describe
sys.path.insert(0, str(ROOT / "src"))
from helpers.BaseReader import BaseReader
from helpers.SDiffRunner import SDiffRunner
from models.general.SDiff import SDiff
from utils import utils


def arguments(dataset):
    parser = argparse.ArgumentParser()
    BaseReader.parse_data_args(parser)
    SDiffRunner.parse_runner_args(parser)
    SDiff.parse_model_args(parser)
    args = parser.parse_args(["--dataset", dataset, "--path", str(DATA), "--num_workers", "0",
                              "--topk", "10", "--metric", "HR,NDCG", "--main_metric", "NDCG@10"])
    args.device = torch.device("cpu")
    args.random_seed = 0
    args.train = 0
    args.load = 1
    args.log_file = "runs/verification.log"
    return args


def verify_projection(model, corpus):
    train = corpus.data_df["train"]
    x = sp.csr_matrix((np.ones(len(train)), (train.user_id, train.item_id)),
                      shape=(model.user_num, model.item_num))
    x.data.fill(1)
    basis = model.basis.numpy().astype(float)
    expected = x @ basis
    np.testing.assert_allclose(model.project().numpy(), expected, atol=1e-4, rtol=1e-4)
    y = sp.diags(1 / np.sqrt(np.maximum(x.sum(axis=1).A1, 1))) @ x
    y = y @ sp.diags(1 / np.sqrt(np.maximum(x.sum(axis=0).A1, 1)))
    residual = basis - y.T @ (y @ basis) - basis * model.frequencies.numpy()
    assert np.linalg.norm(residual, axis=0).max() < 1e-5
    assert np.max(np.abs(basis.T @ basis - np.eye(basis.shape[1]))) < 1e-5


def read_training_log(path, dataset, seed, schedule):
    text = path.read_text(encoding="utf-8")
    if " END: " not in text:
        raise ValueError(f"Incomplete training log: {path}")
    # The argument table truncates long dataset names. Use BaseReader's full record.
    if f'dataset = "{dataset}"' not in text:
        raise ValueError(f"Unexpected dataset in {path}")
    for key, value in {"random_seed": seed, "schedule": schedule,
                       "main_metric": "NDCG@10", "test_all": 0, "eval_batch_size": 256}.items():
        if not re.search(rf"^\s*{key}\s*\|\s*{value}\s*$", text, re.M):
            raise ValueError(f"Unexpected {key} in {path}")
    epochs = re.findall(r"Epoch (\d+)\s+loss=.*?NDCG@10:([0-9.]+)\)", text)
    best = int(re.search(r"Best Iter\(dev\)=\s*(\d+)", text).group(1))
    assert [int(e) for e, _ in epochs] == list(range(1, len(epochs) + 1))
    assert float(epochs[best-1][1]) == max(float(value) for _, value in epochs)
    return text, len(epochs), best


def evaluate(data, runner, log, reverse):
    scores = runner.predict(data)
    assert scores.shape == (len(data), 100)
    metrics = runner.evaluate_method(scores, [10], ["HR", "NDCG"])
    label = "Test" if data.phase == "test" else "Dev"
    recorded = re.findall(rf"{label}\s+After Training: \(([^)]*)\)", log)
    if recorded != [utils.format_metric(metrics)]:
        raise ValueError(f"{label} differs from the training log: {recorded} vs {metrics}")
    # Stable ascending sort puts the positive first among ties, i.e. last in descending order.
    ordering = np.argsort(scores, axis=1, kind="stable")
    ranks = scores.shape[1] - (ordering == 0).argmax(axis=1)
    hits = ranks <= 10
    np.testing.assert_allclose([hits.mean(), (hits / np.log2(1 + ranks)).mean()],
                               [metrics["HR@10"], metrics["NDCG@10"]], rtol=0, atol=1e-12)
    if reverse:
        original = data.candidates
        data.candidates = original[:, ::-1]
        try:
            np.testing.assert_array_equal(scores, runner.predict(data)[:, ::-1])
        finally:
            data.candidates = original
    return metrics, int(hits.sum()), ranks


def audit(dataset, seed, schedule, reverse=False):
    expected = json.loads((ROOT / "results/splits.json").read_text(encoding="utf-8-sig"))
    if describe(dataset) != expected[dataset]:
        raise ValueError("Data differs from the reference splits.")
    args = arguments(dataset)
    args.random_seed = seed
    utils.init_seed(seed)
    corpus = BaseReader(args)
    for part in ("dev", "test"):
        frame = corpus.data_df[part]
        assert not any(i in corpus.train_clicked_set[u] for u,i in zip(frame.user_id, frame.item_id))
    model = SDiff(args, corpus).eval()
    runner = SDiffRunner(args)
    splits = {}
    for phase in ("dev", "test"):
        splits[phase] = model.Dataset(model, corpus, phase)
        splits[phase].prepare()
    for mode in schedule:
        model.schedule = mode
        name = f"SDiff_{dataset}_{mode}"
        prefix = ROOT / "runs" / f"seed{seed}" / name
        weights = prefix.with_suffix(".pt")
        text, epochs, best = read_training_log(prefix.parent / (name + "_train.log"), dataset, seed, mode)
        model.load_model(str(weights))
        verify_projection(model, corpus)
        result = {"dataset": dataset, "schedule": mode, "seed": seed,
                  "epochs": epochs, "best_epoch": best,
                  "weight_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
        for phase, data in splits.items():
            metrics, hits, ranks = evaluate(data, runner, text, reverse)
            result[phase + "_rows"] = len(data)
            result[phase + "_hits"] = hits
            result.update({f"{phase}_{k}": round(float(v), 8) for k, v in metrics.items()})
        path = ROOT / "audit" / f"seed{seed}"
        path.mkdir(exist_ok=True, parents=True)
        np.savetxt(path / f"{name}_ranks.csv", ranks, fmt="%d", header="positive_rank", comments="")
        (path / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dataset", choices=[MOVIES, GROCERY])
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--schedule", choices=["spectral", "uniform", "both"], default="both")
    cli.add_argument("--reverse", action="store_true", help="Reverse all candidate columns and score again.")
    options = cli.parse_args()
    modes = ["spectral", "uniform"] if options.schedule == "both" else [options.schedule]
    audit(options.dataset, options.seed, modes, options.reverse)

