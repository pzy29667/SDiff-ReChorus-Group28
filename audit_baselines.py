"""Re-score saved BPRMF and NeuMF checkpoints; independently reconstruct positive ranks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch
from prepare import ROOT, DATA, MOVIES, GROCERY, describe
from baselines import check_data
sys.path.insert(0, str(ROOT/'src'))
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from models.general.BPRMF import BPRMF
from models.general.NeuMF import NeuMF
from utils import utils


def read_log(prefix, model, dataset, seed):
    log = prefix.with_name(prefix.name+'_train.log').read_text(encoding='utf-8')
    if log.count(' END: ') != 1 or 'Loss is Nan' in log or 'Early stop manually' in log:
        raise ValueError(f'Incomplete log: {prefix}')
    assert f'model_name={model!r}' in log and f'dataset = "{dataset}"' in log
    options = dict(random_seed=seed, test_all=0, main_metric='NDCG@10',
                   eval_batch_size=256, num_neg=1, emb_size=64, dropout=0,
                   epoch=60, early_stop=10, batch_size=256, lr=0.001, l2=0.0,
                   optimizer='Adam', pair_cpu=1)
    if model=='NeuMF':
        options['layers']='[64]'
    for k,v in options.items():
        if not re.search(rf'^\s*{k}\s*\|\s*{re.escape(str(v))}\s*$', log, re.M):
            raise ValueError(f'Unexpected {k} for {prefix}')
    epochs = re.findall(r'Epoch (\d+)\s+loss=[0-9.]+ .*?NDCG@10:([0-9.]+)\)', log)
    best = int(re.search(r'Best Iter\(dev\)=\s*(\d+)', log).group(1))
    assert [int(e) for e,_ in epochs] == list(range(1,len(epochs)+1))
    assert 1 <= best <= len(epochs) <= 60
    assert float(epochs[best-1][1]) == max(float(v) for _,v in epochs)
    return log,len(epochs),best


def args_for(cls, data):
    p = argparse.ArgumentParser()
    for parse in (BaseReader.parse_data_args, BaseRunner.parse_runner_args, cls.parse_model_args):
        parse(p)
    args = p.parse_args(['--dataset',data,'--path',str(DATA),'--num_workers','0',
                         '--topk','10','--metric','HR,NDCG','--main_metric','NDCG@10'])
    args.device = torch.device('cpu')
    args.log_file = 'audit/baselines.log'
    args.train = 0
    return args


@torch.inference_mode()
def evaluate(model, frame, phase, log):
    candidates = np.column_stack([frame.item_id.to_numpy(), frame.neg_items.tolist()])
    users = frame.user_id.to_numpy()
    assert candidates.shape == (len(frame),100)
    batches = []
    for start in range(0,len(frame),256):
        pos = slice(start,start+256)
        uid = torch.tensor(users[pos],dtype=torch.long)
        iid = torch.tensor(candidates[pos],dtype=torch.long)
        scores = model(dict(user_id=uid,item_id=iid,batch_size=len(uid),phase=phase))['prediction']
        assert scores.shape == iid.shape and torch.isfinite(scores).all()
        if start==0:
            flipped = model(dict(user_id=uid,item_id=iid.flip(1),batch_size=len(uid),phase=phase))['prediction']
            torch.testing.assert_close(scores,flipped.flip(1),rtol=1e-5,atol=1e-6)
        batches.append(scores.numpy())
    matrix = np.concatenate(batches)
    results = BaseRunner.evaluate_method(matrix,[10],['HR','NDCG'])
    # Stable ascending order assigns the positive the last place in a descending tie.
    order = np.argsort(matrix,axis=1,kind='stable')
    ranks = 100 - np.argmax(order==0,axis=1)
    hit = ranks<=10
    np.testing.assert_allclose([hit.mean(),(hit/np.log2(1+ranks)).mean()],
                               [results['HR@10'],results['NDCG@10']],atol=1e-12,rtol=0)
    label = 'Dev' if phase=='dev' else 'Test'
    recorded = re.findall(rf'{label}\s+After Training: \(([^)]*)\)',log)
    if recorded != [utils.format_metric(results)]:
        raise ValueError(f'{label}: {recorded} vs {results}')
    return results,ranks


def audit_one(cls, data, corpus, seed):
    name = f'{cls.__name__}_{data}'
    stem = ROOT/'runs'/f'seed{seed}'/name
    weights = stem.with_suffix('.pt')
    log,epochs,best = read_log(stem,cls.__name__,data,seed)
    args = args_for(cls,data)
    model = cls(args,corpus).eval()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    record = dict(dataset=data, model=cls.__name__, seed=seed, epochs=epochs,
                  best_epoch=best,weight_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    for phase in ['dev','test']:
        metrics,ranks = evaluate(model,corpus.data_df[phase],phase,log)
        record[phase+'_rows'] = len(ranks)
        record[phase+'_hits'] = int((ranks<=10).sum())
        record.update({phase+'_'+key:round(float(v),8) for key,v in metrics.items()})
    out = ROOT/'audit'/f'seed{seed}'
    out.mkdir(exist_ok=True,parents=True)
    np.savetxt(out/f'{name}_ranks.csv',ranks,fmt='%d',header='positive_rank',comments='')
    (out/f'{name}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('Verified',name,seed,record['test_HR@10'],record['test_NDCG@10'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--available',action='store_true',help='Check only runs with a completed log.')
    opts = cli.parse_args()
    check_data()
    count = 0
    for data in (GROCERY,MOVIES):
        corpus = BaseReader(args_for(BPRMF,data))
        for cls in [BPRMF,NeuMF]:
            for seed in range(3):
                if opts.available:
                    log = ROOT/'runs'/f'seed{seed}'/f'{cls.__name__}_{data}_train.log'
                    if not log.exists() or ' END: ' not in log.read_text(encoding='utf-8'):
                        continue
                audit_one(cls,data,corpus,seed)
                count += 1
    if not opts.available:
        assert count == 12
    print(count,'baseline checkpoints verified.')

