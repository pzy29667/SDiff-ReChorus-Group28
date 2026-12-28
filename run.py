"""Run ReChorus with a fixed, shared sampled Top-K protocol."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("dataset", choices=["ML_1MTOPK", "Grocery_and_Gourmet_Food"])
parser.add_argument("--schedule", choices=["spectral", "uniform"], default="spectral")
parser.add_argument("--mode", choices=["train", "check", "smoke"], default="train")
parser.add_argument("--model", choices=["SDiff", "BPRMF", "NeuMF"], default="SDiff")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
if not 0 <= args.seed <= 4294967295:
    parser.error("seed must be a non-negative 32-bit integer")
name = f"{args.model}_{args.dataset}"
if args.model == "SDiff":
    name += "_" + args.schedule
elif args.schedule != "spectral":
    parser.error("--schedule is for SDiff")
folder = Path("smoke" if args.mode == "smoke" else "runs") / f"seed{args.seed}"
os.chdir(ROOT)
folder.mkdir(exist_ok=True, parents=True)
log = folder / f"{name}_{args.mode}.log"
weights = folder / f"{name}.pt"
if args.mode == "check" and not weights.exists():
    parser.error(f"Missing {weights}. Run training first.")
options = [
    sys.executable, "src/main.py", "--model_name", args.model, "--dataset", args.dataset,
    "--path", "data", "--random_seed", str(args.seed), "--topk", "10", "--metric", "HR,NDCG",
    "--main_metric", "NDCG@10", "--num_workers", "0", "--test_all", "0",
    "--eval_batch_size", "256", "--test_epoch", "-1", "--save_final_results", "0",
    "--epoch", "1" if args.mode == "smoke" else "60", "--early_stop", "10",
    "--model_path", str(weights), "--log_file", str(log), "--gpu", "",
    "--regenerate", "1", "--l2", "0"
]
if args.model == "SDiff":
    options.extend(["--schedule", args.schedule, "--lr", "0.0001", "--batch_size", "100"])
else:
    options.extend(["--pair_cpu", "1", "--lr", "0.001", "--batch_size", "256", "--emb_size", "64"])
if args.mode == "check":
    options.extend(["--load", "1", "--train", "0"])
env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
           PYTHONUTF8="1", TQDM_DISABLE="1")
if args.model != "SDiff":
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
if args.mode == "train" and weights.exists():
    parser.error(f"{weights} exists. Use --mode check, another seed or a clean copy.")
if log.exists():
    log.replace(log.with_suffix(".log.previous"))
subprocess.run(options, cwd=ROOT, env=env, check=True)

