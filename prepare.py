"""Build the two ReChorus Top-K datasets. Run from the project root."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
from io import BytesIO
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REV = "c164ec4303cc20ddcfbd1b57de366a481811d1e5"
GROCERY = "Grocery_and_Gourmet_Food"
MOVIES = "ML_1MTOPK"
SPLITS = ("train", "dev", "test")


def fetch(path, url, sha256):
    if not path.exists():
        with requests.Session() as session:
            retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
            session.mount("https://", HTTPAdapter(max_retries=retry))
            response = session.get(url, timeout=(15, 90))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != sha256:
            raise ValueError(f"Unexpected download: {url}")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Check the source of {path}")


def download_grocery():
    dest = DATA / GROCERY
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "results/splits.json").read_text(encoding="utf-8-sig"))
    for part in SPLITS:
        path = dest / f"{part}.csv"
        url = f"https://raw.githubusercontent.com/THUwangcy/ReChorus/{REV}/data/{GROCERY}/{part}.csv"
        if not path.exists():
            fetch(path, url, manifest[GROCERY][part]["sha256_lf"])


def sample_candidates(frame, items, clicked, seed):
    rng = np.random.RandomState(seed)
    negatives = rng.choice(items, size=(len(frame), 99))
    for uid, row in zip(frame.user_id, negatives):
        forbidden = clicked[uid].copy()
        for j in range(len(row)):
            while row[j] in forbidden:
                row[j] = rng.choice(items)
            forbidden.add(row[j])
    return negatives.tolist()


def prepare_movies():
    archive = DATA / "ml-1m.zip"
    fetch(archive, "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
          "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20")
    with ZipFile(archive) as z:
        lines = z.read("ml-1m/ratings.dat").replace(b"::", b",")
    frame = pd.read_csv(BytesIO(lines), names=["user_id", "item_id", "rating", "time"])
    frame = frame.loc[frame.rating >= 4, ["user_id", "item_id", "time"]].copy()
    while True:
        keep = ((frame.groupby("user_id").item_id.transform("size") >= 5) &
                (frame.groupby("item_id").user_id.transform("size") >= 5))
        if keep.all():
            break
        frame = frame[keep]
    # Freeze local calendar dates for the ReChorus notebook's day-based cutoffs.
    days = (frame.time + 8 * 3600) // 86400
    days = days - days.min()
    cutoff = int(0.8 * days.max())
    train = frame.loc[days <= cutoff].copy()
    warm = frame.user_id.isin(train.user_id) & frame.item_id.isin(train.item_id)
    later = frame.loc[(days > cutoff) & warm].sort_values("time", kind="stable")
    valid = days.loc[later.index] <= int(0.9 * days.max())
    parts = [train, later.loc[valid].copy(), later.loc[~valid].copy()]
    for key in ("user_id", "item_id"):
        mapping = {value: j for j, value in enumerate(sorted(train[key].unique()), 1)}
        for part in parts:
            part[key] = part[key].map(mapping)
    combined = pd.concat(parts)
    clicked = combined.groupby("user_id").item_id.agg(set).to_dict()
    items = combined.item_id.unique()
    out = DATA / MOVIES
    out.mkdir(parents=True, exist_ok=True)
    for seed, (name, part) in enumerate(zip(SPLITS, parts)):
        if seed:
            part["neg_items"] = sample_candidates(part, items, clicked, seed)
        part.to_csv(out / f"{name}.csv", sep="\t", index=False, lineterminator="\n")


def describe(dataset):
    info = {}
    frames = []
    for name in SPLITS:
        path = DATA / dataset / f"{name}.csv"
        frame = pd.read_csv(path, sep="\t")
        frames.append(frame)
        info[name] = {"rows": len(frame), "users": int(frame.user_id.nunique()),
                      "items": int(frame.item_id.nunique()),
                      "sha256_lf": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    seen = pd.concat(frames).groupby("user_id").item_id.agg(set).to_dict()
    for split, part in zip(SPLITS[1:], frames[1:]):
        duplicates = 0
        for uid, value in zip(part.user_id, part.neg_items):
            negatives = json.loads(value)
            if len(negatives) != 99 or set(negatives) & seen[uid] or min(negatives) < 1:
                raise ValueError(f"Invalid candidates: {dataset} user {uid}")
            duplicates += int(len(set(negatives)) < 99)
        info[split]["rows_with_repeated_negatives"] = duplicates
    return info


if __name__ == "__main__":
    download_grocery()
    prepare_movies()
    actual = {name: describe(name) for name in (MOVIES, GROCERY)}
    print(json.dumps(actual, indent=2))
    expected = ROOT / "results" / "splits.json"
    if expected.exists() and actual != json.loads(expected.read_text(encoding="utf-8-sig")):
        raise ValueError("Data differs from the reference run. Check the CSV files.")

