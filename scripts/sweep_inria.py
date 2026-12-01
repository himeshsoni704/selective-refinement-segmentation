"""Budget sweep on validation images. Run with the repository on PYTHONPATH."""
import argparse
import csv
import math
import random
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from selective_seg.data import load_config, read_manifest, read_sample
from selective_seg.engine import Pipeline, resize_long, sync, tiles

def score_blocks(field, grid):
    scores = []
    for y,x,h,w in grid:
        block = field[y:y+h,x:x+w]
        cells = [cell.mean() for row in np.array_split(block,8)
                 for cell in np.array_split(row,8,axis=1) if cell.size]
        scores.append(float(np.mean(sorted(cells)[-4:])))
    return scores

def detail(method, image, size, device, scout):
    if method == 'cnn':
        logits = scout(image[None].to(device))
        return F.interpolate(logits,image.shape[-2:],mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    if method == 'residual':
        small = resize_long(image[None],size)
        restored = F.interpolate(small,image.shape[-2:],mode='bilinear',align_corners=False)
        return (restored[0]-image).abs().mean(0).numpy()
    rgb = (image.permute(1,2,0).clamp(0,1).numpy()*255).astype('uint8')
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray,100,200)

@torch.inference_mode()
def infer(pipe,image,method,fraction,scout,seed):
    device = pipe.device
    sync(device)
    start = time.perf_counter()
    pc,_ = pipe.overview(image)
    mask = pc.argmax(1)[0]
    sync(device)
    coarse_end = time.perf_counter()
    grid = tiles(*mask.shape,pipe.cfg['tile_size'])
    k = math.floor(len(grid)*fraction)
    swaps = 0
    if 0 < k < len(grid):
        entropy = -(pc[0]*pc[0].clamp_min(1e-7).log()).sum(0).numpy()
        scores = [entropy[y:y+h,x:x+w].mean() for y,x,h,w in grid]
        ranked = sorted(range(len(grid)),key=scores.__getitem__,reverse=True)
        chosen = ranked[:k]
        if method != 'entropy':
            outside = ranked[k:]
            swaps = min(max(1,round(.2*k)),len(outside))
            if method == 'random':
                random.Random(seed).shuffle(outside)
            else:
                evidence = detail(method,image,pipe.cfg['coarse_size'],device,scout)
                values = score_blocks(evidence,grid)
                outside.sort(key=values.__getitem__,reverse=True)
            chosen = chosen[:-swaps]+outside[:swaps]
    else:
        chosen = range(k)
    sync(device)
    routed = time.perf_counter()
    for i in chosen:
        y,x,h,w = grid[i]
        mask[y:y+h,x:x+w] = pipe.refine(image,pc,grid[i],2)
    sync(device)
    end = time.perf_counter()
    return mask,(len(grid),k,swaps,coarse_end-start,routed-coarse_end,end-routed,end-start)

def main():
    p=argparse.ArgumentParser()
    for key in ('run','output','scout'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--passes',type=int,default=3)
    a=p.parse_args()
    cfg=load_config(a.run/'config.json')
    assert cfg['classes']==2
    pipe=Pipeline.from_run(cfg,a.run,torch.device('cuda'),need_selector=False)
    scout=nn.Sequential(nn.Conv2d(3,8,5,stride=2,padding=2),nn.ReLU(),nn.Conv2d(8,1,1)).cuda().eval()
    scout.load_state_dict(torch.load(a.scout,map_location='cpu',weights_only=True)['scout'])
    records=[r for r in read_manifest(a.run/'manifest.json') if r['split']=='val'][:15]
    if not records or a.passes<1: raise ValueError('Empty validation experiment')
    arms=[('entropy',b) for b in (0,.1,.2,.31,.5,1)]
    arms += [(m,.31) for m in ('random','canny','residual','cnn')]
    with a.output.open('x') as f:
        w=csv.writer(f)
        w.writerow('id pass method budget intersection union tiles high swaps coarse_s route_s refine_s total_s'.split())
        for index,r in enumerate(records):
            image,gt=read_sample(r,cfg)
            if index==0:
                infer(pipe,image,'cnn',.31,scout,11)
            for rep in range(a.passes):
                order=arms.copy()
                random.Random(11+index*37+rep).shuffle(order)
                for method,budget in order:
                    pred,stats=infer(pipe,image,method,budget,scout,11+index)
                    valid=gt!=cfg['ignore_index']
                    w.writerow([r['id'],rep,method,budget,int(((pred==1)&(gt==1)).sum()),
                                int((((pred==1)|(gt==1))&valid).sum()),*stats])
                    f.flush()
            print('validated',r['id'],flush=True)
    import collections, statistics
    groups=collections.defaultdict(list)
    with a.output.open() as f:
        for row in csv.DictReader(f): groups[row['method'],row['budget']].append(row)
    for key,rows in groups.items():
        unique=[r for r in rows if r['pass']=='0']
        union=sum(int(r['union']) for r in unique)
        iou=100*sum(int(r['intersection']) for r in unique)/union if union else float('nan')
        print(*key, 'IoU %',round(iou,2),'mean s',round(statistics.mean(float(r['total_s']) for r in rows),3))
if __name__=='__main__': main()
