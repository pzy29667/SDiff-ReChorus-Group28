"""Schedule the 12 baseline runs. Existing successful logs are retained."""
import argparse, json, hashlib, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def check_data():
    specs = json.loads((ROOT/'results/splits.json').read_text(encoding='utf-8-sig'))
    for data, parts in specs.items():
        for phase, desc in parts.items():
            f = ROOT/'data'/data/(phase+'.csv')
            sha = hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            if sha != desc['sha256_lf']:
                raise ValueError(str(f))
    print('All six data files match the reference.', flush=True)

def train(task):
    data, model, seed = task
    dest = ROOT/'runs'/f'seed{seed}'/f'{model}_{data}'
    logfile = dest.with_name(dest.name+'_train.log')
    if dest.with_suffix('.pt').exists():
        if logfile.exists() and 'Test After Training:' in logfile.read_text(encoding='utf-8', errors='replace') and ' END:' in logfile.read_text(encoding='utf-8', errors='replace'):
            print('Kept', task, flush=True)
            return 0
        print('Incomplete run, move its files aside before retrying:', task, flush=True)
        return 2
    print('START', task, flush=True)
    result = subprocess.run([sys.executable,'run.py',data,'--model',model,'--seed',str(seed)], cwd=ROOT)
    print('EXIT', task, result.returncode, flush=True)
    return result.returncode

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, choices=range(1,5), default=2)
    opts = p.parse_args()
    check_data()
    tasks = [(d, m, s) for m in ['NeuMF','BPRMF'] for s in range(3)
             for d in ['ML_1MTOPK','Grocery_and_Gourmet_Food']]
    with ThreadPoolExecutor(opts.jobs) as pool:
        codes = list(pool.map(train, tasks))
    print('All task exit codes:', codes, flush=True)
    sys.exit(int(any(codes)))

