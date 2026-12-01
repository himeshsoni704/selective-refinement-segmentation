"""Locked geographic evaluation of entropy and boosted routing, low/high refiners."""
import argparse
import csv
import json
import random
import re
import time
from pathlib import Path
import numpy as np
import torch
from compare_inria import counts, describe, fit_models, rank
from tile_oracle import optimum
from selective_seg.data import load_config, read_manifest, read_sample
from selective_seg.engine import Pipeline, tiles, sync

def city(rec):
    key=Path(str(rec['id'])).stem.lower()
    m=re.fullmatch(r'(.+?)[_-]?(\d+)',key)
    if not m: raise ValueError('Cannot infer city from '+key)
    return m[1].rstrip('_-')

def exhaust(pipe,im,gt,action,features=False):
    pc,_=pipe.overview(im)
    base=pc.argmax(1)[0]
    grid=tiles(*gt.shape,pipe.cfg['tile_size'])
    ignore=pipe.cfg['ignore_index']
    changes=[]
    for tile in grid:
        y,x,h,w=tile
        sl=np.s_[y:y+h,x:x+w]
        refined=pipe.refine(im,pc,tile,action)
        changes.append(counts(refined,gt[sl],ignore)-counts(base[sl],gt[sl],ignore))
    X=describe(im,pc,grid,pipe.cfg['coarse_size'],True) if features else None
    return counts(base,gt,ignore),np.asarray(changes),X

def timed(pipe,im,method,budget,action,models,weights):
    def stamp():
        sync(pipe.device)
        return time.perf_counter()
    t=[stamp()]
    pc,_=pipe.overview(im)
    mask=pc.argmax(1)[0]
    grid=tiles(*mask.shape,pipe.cfg['tile_size'])
    t.append(stamp())
    X=describe(im,pc,grid,pipe.cfg['coarse_size'],method!='entropy')
    t.append(stamp())
    chosen=rank(method,X,models,weights)[:int(len(grid)*budget)]
    t.append(stamp())
    for j in chosen:
        y,x,h,w=grid[j]
        mask[y:y+h,x:x+w]=pipe.refine(im,pc,grid[j],action)
    t.append(stamp())
    return mask,np.diff(t)*1000

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--passes',type=int,default=3)
    a=p.parse_args()
    records=read_manifest(a.run/'manifest.json')
    with a.previous.open() as f: prior={r['id'] for r in csv.DictReader(f)}
    excluded={city(r) for r in records if r['split'] in ('train','selector') or r['id'] in prior}
    fit=[r for r in records if r['split']=='selector']
    evaluation=[r for r in records if r['split']==a.split and city(r) not in excluded]
    if not evaluation: raise SystemExit('No geographically separate images in requested split; obtain a fresh labelled region.')
    if not fit or a.passes<1: raise ValueError('Invalid split or pass count')
    a.out.mkdir(parents=True,exist_ok=False)
    print('Regions:',sorted({city(r) for r in evaluation}),len(evaluation),'images',flush=True)
    (a.out/'protocol.json').write_text(json.dumps({'split':a.split,'excluded':sorted(excluded),'ids':[r['id'] for r in evaluation],'passes':a.passes},indent=2))
    cfg=load_config(a.run/'config.json')
    pipe=Pipeline.from_run(cfg,a.run,torch.device('cuda'),need_selector=False)
    pipe.cfg['coarse_size']=round(cfg['coarse_size']*1.5)
    rng=random.Random(11)
    with torch.inference_mode(),(a.out/'images.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow('action id pass method budget intersection union coarse_ms features_ms ranking_ms refinement_ms'.split())
        for action in [1,2]:
            features=[]; targets=[]; base=np.zeros(2,dtype=np.int64)
            for rec in fit:
                im,gt=read_sample(rec,cfg)
                b,d,X=exhaust(pipe,im,gt,action,True)
                features.extend(X); targets.extend(d); base+=b
            models,weights=fit_models(features,np.asarray(targets),base)
            budgets=[.1,.15,.2,.25,.31,.35]
            times={k:[] for k in [('entropy',.31)]+[('trees',b) for b in budgets]}
            for rec in fit[:5]:
                im,_=read_sample(rec,cfg)
                keys=list(times); rng.shuffle(keys)
                for m,b in keys:
                    _,ms=timed(pipe,im,m,b,action,models,weights)
                    times[m,b].append(sum(ms))
            target=np.mean(times['entropy',.31])
            affordable=[b for b in budgets if np.mean(times['trees',b])<=target]
            chosen=max(affordable) if affordable else min(budgets)
            print('action',action,'calibrated tree budget',chosen,'affordable',bool(affordable),flush=True)
            bases=[]; changes=[]; ent=[]; totals={}
            for rec in evaluation:
                im,gt=read_sample(rec,cfg)
                base,d,_=exhaust(pipe,im,gt,action)
                bases.append(base);changes.append(d)
                for rep in range(a.passes):
                    arms=list(dict.fromkeys([('entropy',.31),('trees',.2),('trees',chosen)]))
                    rng.shuffle(arms)
                    for m,b in arms:
                        mask,ms=timed(pipe,im,m,b,action,models,weights)
                        pair=counts(mask,gt,cfg['ignore_index'])
                        w.writerow([action,rec['id'],rep,m,b,*pair,*ms])
                        totals.setdefault((m,b),[]).append([*pair,sum(ms)])
                        if rep==0 and m=='entropy': ent.append(pair)
                f.flush()
                print('verified',action,rec['id'],flush=True)
            for key,rows in totals.items():
                i,u,ms=np.mean(rows,axis=0)
                print(action,key,'IoU%',100*i/u,'mean ms',ms,flush=True)
            bases=np.asarray(bases);ent=np.asarray(ent)
            def gap(idx):
                i,u=ent[idx].sum(0)
                oracle=optimum(bases[idx].sum(0),[changes[j] for j in idx],.2)
                return 100*(i/u-oracle)
            idx=np.arange(len(ent)); gen=np.random.default_rng(11)
            samples=[gap(gen.choice(idx,len(idx))) for _ in range(2000)]
            print(action,'entropy31 minus oracle20 pp',gap(idx),'paired 95% CI',np.percentile(samples,[2.5,97.5]),flush=True)
if __name__=='__main__': main()
