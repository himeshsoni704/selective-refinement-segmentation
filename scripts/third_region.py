"""Locked third-region hypothesis. Run once per untouched evaluation cohort."""
import argparse
import csv
import json
import re
import time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

def disagreement(first,second,k):
    if k<1: raise ValueError('Need at least one selected tile')
    return 1-len(set(first[:k]) & set(second[:k]))/k

def city(record):
    return re.sub(r'[-_]?\d+$','',Path(str(record['id'])).stem.lower())

def main():
    import torch,joblib
    from compare_inria import counts,describe,rank
    from tile_oracle import optimum
    from selective_seg.data import load_config,read_manifest,read_sample
    from selective_seg.engine import Pipeline,tiles,sync
    p=argparse.ArgumentParser()
    for key in ('run','models','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--external',type=Path,help='Independent compatible labelled manifest with evaluation records marked test')
    p.add_argument('--inventory',action='store_true')
    a=p.parse_args()
    original=read_manifest(a.run/'manifest.json')
    blocked={'vienna','tyrol-w','tyrol'}
    blocked.update(city(r) for r in original if r['split'] in ('train','selector','val'))
    records=read_manifest(a.external) if a.external else original
    eligible=[r for r in records if r['split']=='test' and city(r) not in blocked]
    if a.external:
        used={str(r['id']) for r in original}
        if any(str(r['id']) in used for r in eligible): raise ValueError('Overlapping external IDs')
    print('Excluded regions:',sorted(blocked),'eligible:',sorted({city(r) for r in eligible}),flush=True)
    if a.inventory: return
    if not eligible: raise SystemExit('No third held-out region. Supply --external with previously unused labelled data.')
    if len(set(map(city,eligible)))!=1: raise SystemExit('Supply a manifest for one predeclared new region.')
    if len(eligible)<3: raise SystemExit('Need at least three independent images')
    models,weights=joblib.load(a.models/'selectors.joblib')
    # Choose the closest measured tree budget on old validation timings, before opening new labels.
    with (a.models/'summary.csv').open() as f: old=list(csv.DictReader(f))
    target=next(float(r['mean_ms']) for r in old if r['method']=='entropy' and float(r['budget'])==.31)
    tree_budget=float(min((r for r in old if r['method']=='trees'),key=lambda r:abs(float(r['mean_ms'])-target))['budget'])
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'protocol.json').write_text(json.dumps(dict(ids=[r['id'] for r in eligible],budget=.31,tree_budget=tree_budget,
        predictor='fraction of entropy top-k tiles replaced by top-k frozen trees',outcome='per-image oracle31 minus entropy31 in IoU points',
        primary='positive Spearman correlation',seed=11),indent=2))
    cfg=load_config(a.run/'config.json')
    pipe=Pipeline.from_run(cfg,a.run,torch.device('cuda'),need_selector=False)
    pipe.cfg['coarse_size']=round(cfg['coarse_size']*1.5)
    observations=[]
    rng=np.random.default_rng(11)
    with torch.inference_mode(),(a.out/'images.csv').open('x') as f:
        w=csv.writer(f);w.writerow('id disagreement ranking_loss_pp entropy_I entropy_U trees_I trees_U entropy_ms trees_ms'.split())
        for index,r in enumerate(eligible):
            im,gt=read_sample(r,cfg)
            grid=tiles(*gt.shape,cfg['tile_size'])
            k=int(.31*len(grid))
            pc,_=pipe.overview(im)
            coarse=pc.argmax(1)[0]
            base=counts(coarse,gt,cfg['ignore_index'])
            X=describe(im,pc,grid,pipe.cfg['coarse_size'],True)
            er=rank('entropy',X,models,weights)
            tr=rank('trees',X,models,weights)
            score=disagreement(er,tr,k)
            delta=[]
            for tile in grid:
                y,x,h,b=tile;sl=np.s_[y:y+h,x:x+b]
                high=pipe.refine(im,pc,tile,2)
                delta.append(counts(high,gt[sl],cfg['ignore_index'])-counts(coarse[sl],gt[sl],cfg['ignore_index']))
            delta=np.array(delta)
            e=base+delta[er[:k]].sum(0)
            t=base+delta[tr[:int(tree_budget*len(grid))]].sum(0)
            if base[1]==0 or e[1]==0: raise ValueError('Undefined building IoU for '+r['id'])
            loss=100*(optimum(base,[delta],.31)-e[0]/e[1])
            ms={'entropy':[],'trees':[]}
            for rep in range(3):
                for m in rng.permutation(['entropy','trees']):
                    sync(pipe.device);start=time.perf_counter()
                    q,_=pipe.overview(im)
                    mask=q.argmax(1)[0]
                    z=describe(im,q,grid,pipe.cfg['coarse_size'],m=='trees')
                    order=rank(m,z,models,weights)
                    for j in order[:int((.31 if m=='entropy' else tree_budget)*len(grid))]:
                        y,x,h,b=grid[j];mask[y:y+h,x:x+b]=pipe.refine(im,q,grid[j],2)
                    sync(pipe.device);ms[m].append(1000*(time.perf_counter()-start))
            obs=[score,loss,*e,*t,np.mean(ms['entropy']),np.mean(ms['trees'])]
            observations.append(obs);w.writerow([r['id'],*obs]);f.flush()
            print('verified',r['id'],flush=True)
    arr=np.asarray(observations)
    def corr(v):
        return spearmanr(v[:,0],v[:,1]).statistic if all(np.ptp(v[:,i])>0 for i in (0,1)) else np.nan
    boot=[corr(arr[rng.integers(len(arr),size=len(arr))]) for _ in range(2000)]
    report={'n':len(arr),'rho':corr(arr),'bootstrap95':np.nanpercentile(boot,[2.5,97.5]).tolist(),
            'entropy_iou_pct':100*arr[:,2].sum()/arr[:,3].sum(),'trees_iou_pct':100*arr[:,4].sum()/arr[:,5].sum(),
            'entropy_ms':arr[:,6].mean(),'trees_ms':arr[:,7].mean(),'trees_budget':tree_budget}
    print(report);(a.out/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()
