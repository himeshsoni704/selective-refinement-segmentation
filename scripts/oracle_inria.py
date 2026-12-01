"""Paired two-policy retrospective audit. Times are observed, not constrained."""
import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

def summarize(arr):
    i,u,t=arr.sum(0)
    return np.array([100*i/u if u else np.nan,1000*t/len(arr)])

def oracle(e,t):
    ratio=e[:,0].sum()/e[:,1].sum()
    for _ in range(len(e)+2):
        advantage=(t[:,0]-e[:,0])-ratio*(t[:,1]-e[:,1])
        use=(advantage>0)|((advantage==0)&(t[:,2]<e[:,2]))
        result=np.where(use[:,None],t,e)
        updated=result[:,0].sum()/result[:,1].sum()
        if abs(updated-ratio)<1e-13: return result,use
        ratio=updated
    raise RuntimeError('Oracle did not converge')

def audit(path,out):
    data=defaultdict(lambda:defaultdict(dict))
    for r in csv.DictReader(path.open()):
        m=r['method']
        if (m,float(r['budget'])) not in [('entropy',.31),('transformer',.2)]: continue
        passes=data[r['id']][m]
        p=int(r['pass'])
        if p in passes: raise ValueError('Duplicate image/method/pass')
        passes[p]=(int(r['intersection']),int(r['union']),float(r['seconds']))
    ids=sorted(data)
    if not ids: raise ValueError('No matching policies')
    arrays=[]
    for m in ('entropy','transformer'):
        rows=[]
        for image in ids:
            passes=data[image][m]
            if set(passes)!=set(data[ids[0]]['entropy']) or not passes: raise ValueError('Incomplete pairs')
            if len({v[:2] for v in passes.values()})!=1: raise ValueError('Predictions vary across timing passes')
            rows.append(np.mean(list(passes.values()),axis=0))
        arrays.append(np.array(rows))
    e,t=arrays
    picked,use=oracle(e,t)
    out.mkdir(parents=True,exist_ok=False)
    with (out/'pairs.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['image','entropy_iou_pct','transformer_iou_pct','entropy_ms','transformer_ms','oracle_choice'])
        for name,a,b,c in zip(ids,e,t,use):
            ea,ta=summarize(a[None]),summarize(b[None])
            w.writerow([name,ea[0],ta[0],ea[1],ta[1],'transformer' if c else 'entropy'])
    rng=np.random.default_rng(11)
    deltas=[]
    for _ in range(3000):
        idx=rng.integers(len(e),size=len(e))
        deltas.append(summarize(t[idx])-summarize(e[idx]))
    report={'images':len(ids),'metrics':['building_iou_pct','mean_ms'],
            'entropy_31':summarize(e).tolist(),'transformer_20':summarize(t).tolist(),
            'oracle':summarize(picked).tolist(),'oracle_transformer_choices':int(use.sum()),
            'individual_iou_wins':int(np.sum(t[:,0]*e[:,1]>e[:,0]*t[:,1])),
            'paired_transformer_minus_entropy_95pct_interval':np.percentile(deltas,[2.5,97.5],axis=0).tolist()}
    # Exact observed mean-time constraint for a small pilot.
    if len(ids)<=18:
        best=e.copy()
        best_score=summarize(e)[0]
        for bits in itertools.product((False,True),repeat=len(ids)):
            selected=np.where(np.array(bits)[:,None],t,e)
            if selected[:,2].sum()>e[:,2].sum(): continue
            score=summarize(selected)[0]
            if score>best_score: best,best_score=selected,score
        report['oracle_at_entropy_mean_latency']=summarize(best).tolist()
    print(json.dumps(report,indent=2))
    (out/'report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path); p.add_argument('out',type=Path)
    a=p.parse_args(); audit(a.csv,a.out)
