"""Post-hoc Tyrol/Vienna diagnosis using the locked pilot and actual evaluation IDs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from tile_oracle import optimum

def metrics(items):
    base=sum(v[0] for v in items)
    ds=[v[1] for v in items]
    selected=base.copy()
    for _,d,e in items:
        k=int(.31*len(e))
        selected+=d[np.argsort(-e,kind='stable')[:k]].sum(0)
    e31=selected[0]/selected[1]
    o20=optimum(base,ds,.20)
    o31=optimum(base,ds,.31)
    mass=top=0.
    for _,d,_ in items:
        gain=np.maximum(d[:,0]-o20*d[:,1],0)
        mass+=gain.sum()
        k=int(.20*len(d))
        top+=np.sort(gain)[::-1][:k].sum()
    return 100*np.array([e31,o20,o31,o31-o20,o31-e31,e31-o20,top/mass if mass else np.nan])

def main():
    import torch
    from compare_inria import counts,describe
    from selective_seg.data import load_config,read_manifest,read_sample
    from selective_seg.engine import Pipeline,tiles
    p=argparse.ArgumentParser()
    for name in ('run','tyrol','vienna','out'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=1000)
    a=p.parse_args()
    ids=list(dict.fromkeys(row['id'] for row in csv.DictReader(a.tyrol.open()) if row['method']=='coarse'))
    groups={'Tyrol':ids,'Vienna':json.loads(a.vienna.read_text())['ids']}
    if set(ids)&set(groups['Vienna']): raise ValueError('Overlapping cohorts')
    rec={r['id']:r for r in read_manifest(a.run/'manifest.json')}
    cfg=load_config(a.run/'config.json')
    pipe=Pipeline.from_run(cfg,a.run,torch.device('cuda'),need_selector=False)
    pipe.cfg['coarse_size']=round(1.5*cfg['coarse_size'])
    a.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(11)
    boots={}; point={}
    names=['entropy31','oracle20','oracle31','extra_coverage_pp','ranking_loss_pp','headline_gap_pp','positive_gain_top20_pct']
    with (a.out/'tiles.csv').open('x') as f:
        w=csv.writer(f); w.writerow('region image y x height width entropy delta_I delta_U'.split())
        for name,keys in groups.items():
            items=[]
            for key in keys:
                im,gt=read_sample(rec[key],cfg)
                with torch.inference_mode():
                    pc,_=pipe.overview(im)
                    coarse=pc.argmax(1)[0]
                    grid=tiles(*gt.shape,cfg['tile_size'])
                    e=describe(im,pc,grid,pipe.cfg['coarse_size'],False)[:,0]
                    changes=[]
                    for tile,ent in zip(grid,e):
                        y,x,h,b=tile; sl=np.s_[y:y+h,x:x+b]
                        high=pipe.refine(im,pc,tile,2)
                        d=counts(high,gt[sl],cfg['ignore_index'])-counts(coarse[sl],gt[sl],cfg['ignore_index'])
                        changes.append(d);w.writerow([name,key,*tile,ent,*d])
                    items.append((counts(coarse,gt,cfg['ignore_index']),np.array(changes),e))
                f.flush();print('verified',name,key,flush=True)
            point[name]=metrics(items)
            expected={'Tyrol':(58.263,56.723),'Vienna':(47.746,49.015)}[name]
            if not np.allclose(point[name][:2],expected,atol=.005,rtol=0):
                raise ValueError(f'{name} differs from reported run: {point[name][:2]}')
            boots[name]=np.array([metrics([items[j] for j in rng.integers(len(items),size=len(items))]) for _ in range(a.bootstrap)])
    point['Vienna_minus_Tyrol']=point['Vienna']-point['Tyrol']
    boots['Vienna_minus_Tyrol']=boots['Vienna']-boots['Tyrol']
    with (a.out/'summary.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['region','metric','estimate','ci_low','ci_high'])
        for name,v in point.items():
            for j,m in enumerate(names):
                row=[name,m,v[j],*np.nanpercentile(boots[name][:,j],[2.5,97.5])]
                w.writerow(row);print(*row)
if __name__=='__main__': main()
