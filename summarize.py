"""Validate every exported test rank and summarize paired seeds."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as st

import numpy as np
import pandas as pd
from prepare import DATA, GROCERY, MOVIES, ROOT


def save_csv(name, rows):
    path = ROOT / "results" / name
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(ranks):
    hits = ranks <= 10
    return float(hits.mean()), float(np.mean(hits / np.log2(ranks+1)))


def summarize(seeds):
    detailed, overview, groups = [], [], []
    for dataset in (MOVIES, GROCERY):
        train = pd.read_csv(DATA / dataset / "train.csv", sep="\t")
        test = pd.read_csv(DATA / dataset / "test.csv", sep="\t").sort_values(["user_id", "time"])
        warm = test.item_id.isin(train.item_id).to_numpy()
        for mode in ("spectral","uniform"):
            name = f"SDiff_{dataset}_{mode}"
            records = []
            for seed in seeds:
                prefix = ROOT / "audit" / f"seed{seed}"
                row = json.loads((prefix / f"{name}.json").read_text())
                weight = ROOT / "runs" / f"seed{seed}" / f"{name}.pt"
                assert row["weight_sha256"] == hashlib.sha256(weight.read_bytes()).hexdigest()
                assert (row["dataset"],row["schedule"],row["seed"]) == (dataset,mode,seed)
                ranks = np.loadtxt(prefix / f"{name}_ranks.csv", skiprows=1, dtype=int)
                assert len(ranks)==len(test) and ranks.min()>=1 and ranks.max()<=100
                assert int((ranks<=10).sum()) == row["test_hits"]
                for key, val in zip(("test_HR@10","test_NDCG@10"), metrics(ranks)):
                    assert round(val,8) == row[key]
                if dataset == GROCERY:
                    for subgroup, mask in [("seen",warm), ("unseen",~warm)]:
                        hr, ndcg = metrics(ranks[mask])
                        groups.append(dict(seed=seed, schedule=mode, target_item=subgroup,
                                           rows=int(mask.sum()),hits=int((ranks[mask]<=10).sum()),
                                           HR10=round(hr,8),NDCG10=round(ndcg,8)))
                detailed.append(row)
                records.append(row)
            summary = dict(dataset=dataset, schedule=mode, n=len(seeds))
            for metric in ("HR@10", "NDCG@10"):
                values = [r["test_"+metric] for r in records]
                summary[metric+"_mean"] = round(st.mean(values),8)
                summary[metric+"_sd"] = round(st.stdev(values),8) if len(values)>1 else ""
            overview.append(summary)
    print(*overview, sep="\n")
    save_csv("summary.csv", detailed)
    save_csv("mean_sd.csv", overview)
    save_csv("grocery_targets.csv", groups)


if __name__ == "__main__":
    summarize([0,1,2])
