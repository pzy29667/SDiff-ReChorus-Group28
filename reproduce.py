"""Reproduce all experiments in a fresh working tree, then verify and summarize."""
import argparse
from pathlib import Path
import subprocess
import sys
from baselines import check_data,ROOT


def call(*args):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,5),default=2)
    cli.add_argument('--check-only',action='store_true',help='Verify existing weights and rebuild result tables.')
    args = cli.parse_args()
    if not (ROOT/'data'/'ML_1MTOPK'/'train.csv').is_file():
        call('prepare.py')
    check_data()
    if not args.check_only:
        call('baselines.py','--jobs',str(args.jobs))
        for data in ['ML_1MTOPK','Grocery_and_Gourmet_Food']:
            for mode in ['spectral','uniform']:
                for seed in range(3):
                    base = ROOT/'runs'/f'seed{seed}'/f'SDiff_{data}_{mode}'
                    log = base.with_name(base.name+'_train.log')
                    if base.with_suffix('.pt').exists() and log.is_file() and ' END: ' in log.read_text(encoding='utf-8'):
                        print('Kept',base.name,seed,flush=True)
                        continue
                    call('run.py',data,'--schedule',mode,'--seed',str(seed))
    for script in ('audit_sdiff.py','audit_baselines.py','compare.py'):
        call(script)

