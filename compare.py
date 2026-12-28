"""Summarize 18 main results and six uniform-noise controls from per-row ranks."""
from pathlib import Path
import hashlib
import json
import statistics as st
import re
import numpy as np
import pandas as pd
from prepare import MOVIES,GROCERY,ROOT,DATA
from baselines import check_data
from summarize import metrics,save_csv

MODELS = ['BPRMF','NeuMF','S-Diff']
CONTROL = 'S-Diff (uniform)'
METRICS = ('HR@10','NDCG@10')
DATASETS = [MOVIES,GROCERY]


def load_run(dataset, model, seed, info):
    tag = {'S-Diff':f'SDiff_{dataset}_spectral',CONTROL:f'SDiff_{dataset}_uniform'}.get(model,f'{model}_{dataset}')
    audit = ROOT/'audit'/f'seed{seed}'
    run = ROOT/'runs'/f'seed{seed}'
    raw = json.loads((audit/(tag+'.json')).read_text(encoding='utf-8'))
    assert raw['dataset']==dataset and raw['seed']==seed
    if model in MODELS[:2]:
        assert raw['model']==model
    else:
        assert raw['schedule']==tag.rsplit('_',1)[1]
    weight = run/(tag+'.pt')
    assert raw['weight_sha256']==hashlib.sha256(weight.read_bytes()).hexdigest()
    text = (run/(tag+'_train.log')).read_text(encoding='utf-8')
    assert text.count(' END: ')==1
    assert int(re.search(r'Best Iter\(dev\)=\s*(\d+)',text).group(1))==raw['best_epoch']
    assert len(re.findall(r'Epoch \d+\s+loss=',text))==raw['epochs']
    for split, label in [('test','Test'),('dev','Dev')]:
        assert raw[split+'_rows']==info[split]['rows']
        logged = re.findall(label+r'\s+After Training: \(HR@10:([\d.]+),NDCG@10:([\d.]+)\)',text)
        assert len(logged)==1
        for k,x in zip(METRICS,logged[0]):
            assert abs(raw[split+'_'+k]-float(x))<=0.00005001
    r = np.loadtxt(audit/(tag+'_ranks.csv'),skiprows=1,dtype=int)
    assert len(r)==info['test']['rows'] and r.min()>=1 and r.max()<=100
    assert int((r<=10).sum())==raw['test_hits']
    assert all(round(x,8)==raw['test_'+k] for x,k in zip(metrics(r),METRICS))
    row = dict(dataset=dataset,model=model,seed=seed)
    row.update({k:v for k,v in raw.items() if k not in ('dataset','model','seed','schedule')})
    return row,r


def compare():
    check_data()
    splits = json.loads((ROOT/'results/splits.json').read_text(encoding='utf-8-sig'))
    bands = []
    records,main,ablation,slices,changes,stats = [],[],[],[],[],[]
    for data in DATASETS:
        frames = [pd.read_csv(DATA/data/(s+'.csv'),sep='\t').sort_values(['user_id','time'])
                  for s in ('train','dev','test')]
        train,dev,test = frames
        full = pd.concat(frames)
        assert not full.duplicated(['user_id','item_id']).any()
        t0 = train.groupby('user_id').time.max()
        t1 = dev.groupby('user_id').time.min()
        t2 = test.groupby('user_id').time.min()
        assert (t0.reindex(t1.index)<=t1).all() and (t0.reindex(t2.index)<=t2).all()
        lastdev = dev.groupby('user_id').time.max()
        both = lastdev.index.intersection(t2.index)
        assert (lastdev.loc[both]<=t2.loc[both]).all()
        warm = test.item_id.isin(train.item_id).to_numpy()
        user = test.user_id.to_numpy()
        stats.append(dict(dataset=data,users=full.user_id.nunique(),items=full.item_id.nunique(),
                     train_rows=len(train),dev_rows=len(dev),test_rows=len(test),
                     test_users=len(t2),max_test_rows_per_user=test.user_id.value_counts().max(),
                     train_end_equals_test_start=int((t0.reindex(t2.index)==t2).sum()),
                     train_unseen_item_rows=int((~warm).sum())))
        group = {}
        for model in MODELS+[CONTROL]:
            paired = []
            for seed in range(3):
                row,ranks = load_run(data,model,seed,splits[data])
                records.append(row)
                paired.append(metrics(ranks))
                hit = ranks<=10
                bands.append(dict(dataset=data,model=model,seed=seed,
                                  top1=int((ranks==1).sum()), top3=int((ranks<=3).sum()),
                                  rank4_to_10=int(((ranks>=4)&hit).sum()),top10=int(hit.sum())))
                ndcg = hit / np.log2(1+ranks)
                extra = dict(dataset=data,model=model,seed=seed)
                by_user = pd.DataFrame({'hit':hit,'ndcg':ndcg,'uid':user}).groupby('uid').mean()
                slices.append(dict(**extra,subset='equal_user',n=len(by_user),
                                   HR10=round(by_user.hit.mean(),8),NDCG10=round(by_user.ndcg.mean(),8)))
                for label,mask in [('seen_item',warm),('unseen_item',~warm)]:
                    if not mask.any():
                        continue
                    hr,n = metrics(ranks[mask])
                    slices.append(dict(**extra,subset=label,n=int(mask.sum()),
                                       HR10=round(hr,8),NDCG10=round(n,8)))
            group[model] = np.array(paired)
            summary = dict(dataset=data,model=model,n=3)
            for key,values in zip(METRICS,zip(*paired)):
                summary[key+'_mean'] = round(st.mean(values),8)
                summary[key+'_sd'] = round(st.stdev(values),8)
            if model!=CONTROL:
                main.append(summary)
            if model in ('S-Diff',CONTROL):
                ablation.append(summary)
        for i,metric in enumerate(METRICS):
            best = max(MODELS[:2],key=lambda m:group[m][:,i].mean())
            for ref in [best,CONTROL]:
                a,b = group['S-Diff'][:,i],group[ref][:,i]
                delta = float(a.mean()-b.mean())
                changes.append(dict(dataset=data,metric=metric,reference=ref,
                                    difference=round(delta,8),relative_pct=round(100*delta/b.mean(),6),
                                    sdiff_seed_wins=int((a>b).sum()),ties=int((a==b).sum())))
    assert len(records)==24 and len(main)==6 and len(ablation)==4
    save_csv('rank_bands.csv',bands)
    save_csv('all_runs.csv',records)
    save_csv('baseline_results.csv',[r for r in records if r['model'] in MODELS[:2]])
    save_csv('six_group_comparison.csv',main)
    save_csv('ablation.csv',ablation)
    save_csv('sdiff_changes.csv',changes)
    save_csv('sensitivity.csv',slices)
    save_csv('data_statistics.csv',stats)
    print('Verified 24 runs, including 18 main and 6 ablation runs.')
    print(pd.DataFrame(main).to_string(index=False))
    print(pd.DataFrame(changes).to_string(index=False))


if __name__=='__main__':
    compare()

