"""Exact fixed-call tile oracle versus saved policies on matching validation images."""
import argparse,csv,math
from pathlib import Path
import numpy as np

def optimum(base,changes,budget):
    ratio=base[0]/base[1]
    for _ in range(100):
        total=base.copy()
        for values in changes:
            k=math.floor(budget*len(values))
            idx=np.argsort(-(values[:,0]-ratio*values[:,1]),kind='stable')[:k]
            total+=values[idx].sum(axis=0)
        new=total[0]/total[1]
        if abs(new-ratio)<1e-12: return new
        ratio=new
    raise RuntimeError('oracle failed to converge')

def main():
    import torch
    from compare_inria import counts
    from selective_seg.engine import Pipeline,tiles
    from selective_seg.data import load_config,read_sample,read_manifest
    p=argparse.ArgumentParser()
    for key in ('run','csv','out'): p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    rows=[r for r in csv.DictReader(a.csv.open()) if int(r['pass'])==0]
    baseline={r['id']:r for r in rows if r['method']=='coarse'}
    high={r['id']:r for r in rows if r['method']=='high'}
    records={r['id']:r for r in read_manifest(a.run/'manifest.json') if r['split']=='val'}
    cfg=load_config(a.run/'config.json')
    pipe=Pipeline.from_run(cfg,a.run,torch.device('cuda'),need_selector=False)
    pipe.cfg['coarse_size']=round(1.5*cfg['coarse_size'])
    base=np.zeros(2,dtype=np.int64)
    changes=[]
    def check(pair,row):
        if list(pair)!=[int(row['intersection']),int(row['union'])]:
            raise ValueError('Checkpoint/image mismatch: '+row['id'])
    with torch.inference_mode():
        for img,row in baseline.items():
            im,gt=read_sample(records[img],cfg)
            pc,_=pipe.overview(im)
            coarse=pc.argmax(1)[0]
            b=counts(coarse,gt,cfg['ignore_index'])
            check(b,row)
            diffs=[]
            for tile in tiles(*gt.shape,cfg['tile_size']):
                y,x,h,w=tile
                sl=np.s_[y:y+h,x:x+w]
                refined=pipe.refine(im,pc,tile,2)
                diffs.append(counts(refined,gt[sl],cfg['ignore_index'])-counts(coarse[sl],gt[sl],cfg['ignore_index']))
            check(b+np.sum(diffs,axis=0),high[img])
            changes.append(np.array(diffs))
            base+=b
            print('verified',img,flush=True)
    with a.out.open('x') as f:
        writer=csv.writer(f)
        writer.writerow(['budget','method','iou_pct','oracle_iou_pct','gap_pp'])
        for budget in (.1,.2,.31):
            ceiling=100*optimum(base,changes,budget)
            subset=[r for r in rows if float(r['budget'])==budget]
            for m in sorted({r['method'] for r in subset}):
                group=[r for r in subset if r['method']==m]
                if sorted(r['id'] for r in group)!=sorted(baseline): raise ValueError('Unpaired images')
                score=100*sum(int(r['intersection']) for r in group)/sum(int(r['union']) for r in group)
                if score>ceiling+1e-6: raise ValueError('Observed policy exceeds oracle')
                writer.writerow([budget,m,score,ceiling,ceiling-score])
                print(f'{budget:.0%} {m:16} IoU {score:.3f} oracle {ceiling:.3f} gap {ceiling-score:.3f}')
if __name__=='__main__': main()
