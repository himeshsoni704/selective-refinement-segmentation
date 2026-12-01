"""Validation study. Place next to run_inria_anchors.py and set PYTHONPATH to repo."""
import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
import joblib

from run_inria_anchors import Reader, VIEWS, crop, entropy
from selective_seg.cli import apply_calibration
from selective_seg.data import load_config, read_manifest, read_sample
from selective_seg.engine import Pipeline, resize_long, sync, tiles

def positions(tile):
    y,x,h,w = tile
    if min(h,w)<200:
        return []
    return [(int(a),int(b)) for a in np.unique(np.linspace(y+100,y+h-100,3).astype(int))
            for b in np.unique(np.linspace(x+100,x+w-100,3).astype(int))]

def region(y,x):
    return (slice(y-100,y+100),slice(x-100,x+100))

def totals(mask,gt):
    return int(((mask==1)&(gt==1)).sum()),int((((mask==1)|(gt==1))&(gt!=255)).sum())

def components(mask):
    return cv2.connectedComponentsWithStats(np.ascontiguousarray(mask,np.uint8),connectivity=8)

def hits(mask,labels,area,ids):
    _,pred,stats,_=components(mask)
    counts=stats[:,4]
    out=set()
    for i in ids:
        x,y,w,h,n=area[i]
        sl=np.s_[y:y+h,x:x+w]
        k,inter=np.unique(pred[sl][labels[sl]==i],return_counts=True)
        if np.any((k!=0)&(2*inter>=n+counts[k]-inter)): out.add(i)
    return out

def maps(im,pc,size):
    gray=cv2.cvtColor((im.permute(1,2,0).numpy().clip(0,1)*255).astype('uint8'),cv2.COLOR_RGB2GRAY)
    corner=cv2.cornerMinEigenVal(gray,3)
    small=resize_long(im[None],size)
    residual=(im-F.interpolate(small,im.shape[-2:],mode='bilinear',align_corners=False)[0]).abs().mean(0)
    return (corner,entropy(pc).numpy(),pc[1].numpy(),residual.numpy())

def descriptor(fields,pos):
    vals=[]
    for field in fields:
        a=field[region(*pos)]
        vals.extend((a.mean(),np.quantile(a,.95),a.max()))
    return vals

def train_context(pipe,records,args):
    torch.manual_seed(args.seed)
    rng=random.Random(args.seed)
    models=[Reader().to(args.device)]
    models.append(copy.deepcopy(models[0]))
    teachers=copy.deepcopy(models[1].enc).eval().requires_grad_(False)
    predictor=nn.Conv2d(16,16,1).to(args.device)
    opts=[torch.optim.Adam(m.parameters(),lr=.001) for m in models[:1]]
    opts.append(torch.optim.Adam([*models[1].parameters(),*predictor.parameters()],lr=.001))
    for step in range(args.steps):
        if step%8==0:
            im,gt=read_sample(rng.choice(records),pipe.cfg)
            with torch.no_grad(): pc=pipe.overview(im)[0][0]
        y=rng.randrange(100,gt.shape[0]-99)
        x=rng.randrange(100,gt.shape[1]-99)
        rgb=crop(im,y,x,VIEWS[0]).to(args.device)
        wide=crop(im,y,x,(500,500,160,160)).to(args.device)
        wide[:,:,47:113,47:113]=0
        prior=crop(pc,y,x,VIEWS[0]).to(args.device).clamp_min(1e-7).log()
        truth=gt[region(y,x)].long().to(args.device)[None]
        for i,m in enumerate(models):
            context=m.enc(wide).mean((2,3),keepdim=True)
            local=m.enc(rgb)
            logits=prior+m.head(torch.cat([local,context.expand_as(local),prior],1))
            loss=F.cross_entropy(logits,truth,ignore_index=255)
            if i:
                with torch.no_grad(): target=teachers(rgb).mean((2,3),keepdim=True)
                loss=loss+.1*F.mse_loss(F.normalize(predictor(context),dim=1),F.normalize(target,dim=1))
            opts[i].zero_grad()
            loss.backward()
            opts[i].step()
        with torch.no_grad():
            for t,s in zip(teachers.parameters(),models[1].enc.parameters()): t.lerp_(s,.01)
    return [m.eval() for m in models]

@torch.no_grad()
def contextual(m,im,pc,pos,dev):
    y,x=pos
    rgb=crop(im,y,x,VIEWS[0]).to(dev)
    wide=crop(im,y,x,(500,500,160,160)).to(dev)
    wide[:,:,47:113,47:113]=0
    prior=crop(pc,y,x,VIEWS[0]).to(dev).clamp_min(1e-7).log()
    local=m.enc(rgb)
    logits=prior+m.head(torch.cat([local,m.enc(wide).mean((2,3),keepdim=True).expand_as(local),prior],1))
    return logits.argmax(1)[0].cpu()

def main():
    p=argparse.ArgumentParser()
    for k in ('run','scout_run','output'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--device',type=torch.device,default='cuda')
    p.add_argument('--a4-actions',type=Path,help='Verified matching image IDs mapped to row-major tile actions 0/1/2; 0=skip')
    a=p.parse_args()
    cfg=load_config(a.run/'config.json')
    assert cfg['classes']==2 and cfg['ignore_index']==255
    cfg=apply_calibration(cfg,a.run/'calibration.json',a.run)
    pipe=Pipeline.from_run(cfg,a.run,a.device,need_selector=True)
    reader=Reader().to(a.device).eval()
    reader.load_state_dict(torch.load(a.scout_run,map_location=a.device,weights_only=True)['reader'])
    records=read_manifest(a.run/'manifest.json')
    parts={k:[r for r in records if r['split']==k] for k in ('train','selector','val')}
    if not all(parts.values()): raise ValueError('missing required split')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'config.json').write_text(json.dumps(vars(a),default=str))
    ctx=train_context(pipe,parts['train'],a)
    torch.save([m.state_dict() for m in ctx],a.output/'context.pt')
    external=json.loads(a.a4_actions.read_text()) if a.a4_actions else None
    features,targets=[],[]
    with (a.output/'results.csv').open('x') as f,(a.output/'diagnostic.csv').open('x') as g,torch.no_grad():
        w,d=csv.writer(f),csv.writer(g)
        w.writerow(['image','policy','intersection','union','selected_tiles','seconds_offline'])
        d.writerow(['image','controller','small','missed','forced_recovered','recovered_on_skipped_majority_tile'])
        for split in ('selector','val'):
            if split=='val':
                if not features: raise ValueError('no fitting windows')
                knn=make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=min(7,len(features)),weights='distance'))
                knn.fit(features,targets)
                joblib.dump(knn,a.output/'knn.joblib')
            for rec in parts[split][:15 if split=='val' else None]:
                im,gt=read_sample(rec,cfg)
                pc=pipe.overview(im)[0][0]
                base=pc.argmax(0)
                grid=tiles(*base.shape,cfg['tile_size'])
                if external is None:
                    _,info=pipe.predict(im,'selective',diagnostics=False)
                    actions=info['final_actions']
                else: actions=external[rec['id']]
                if len(actions)!=len(grid) or any(i not in (0,1,2) for i in actions): raise ValueError('bad actions')
                fields=maps(im,pc,cfg['coarse_size'])
                policies=('center','corners','entropy','knn','oracle','context','jepa')
                masks={k:base.clone() for k in policies} if split=='val' else {}
                if split=='val':
                    forced,_=pipe.predict(im,'high',diagnostics=False)
                    _,lab,area,_=components((gt==1).numpy())
                    ids=np.flatnonzero(area[:,4]<400)
                    ids=ids[ids!=0]
                    missed=set(ids)-hits(base.numpy(),lab,area,ids)
                    recovered=missed & hits(forced.numpy(),lab,area,ids)
                    skipped=0
                    for i in recovered:
                        x,y,ww,hh,_=area[i]
                        yy,xx=np.where(lab[y:y+hh,x:x+ww]==i)
                        idx=((yy+y)//cfg['tile_size'])*int(np.ceil(base.shape[1]/cfg['tile_size']))+(xx+x)//cfg['tile_size']
                        skipped+=actions[np.bincount(idx).argmax()]==0
                    d.writerow([rec['id'],'external' if external else 'pilot',len(ids),len(missed),len(recovered),skipped])
                    g.flush()
                    w.writerow([rec['id'],'coarse',*totals(base,gt),0,''])
                    w.writerow([rec['id'],'forced_high',*totals(forced,gt),len(grid),''])
                for tile,action in zip(grid,actions):
                    if not action: continue
                    pp=positions(tile)
                    if not pp: continue
                    X=[descriptor(fields,pos) for pos in pp]
                    gains,preds=[],[]
                    for y,x in pp:
                        sl=region(y,x)
                        pred=reader(im,pc,y,x,[],a.device).argmax(1)[0].cpu()
                        truth=gt[sl]
                        gain=((pred==truth).int()-(base[sl]==truth).int())[truth!=255].sum().item()
                        gains.append(gain)
                        preds.append(pred)
                    if split=='selector':
                        features.extend(X)
                        targets.extend(gains)
                        continue
                    indexes={'center':len(pp)//2,'corners':np.argmax(np.array(X)[:,1]),'entropy':np.argmax(np.array(X)[:,3]),'knn':np.argmax(knn.predict(X)),'oracle':np.argmax(gains)}
                    for k,j in indexes.items(): masks[k][region(*pp[j])]=preds[j]
                    pos=pp[indexes['knn']]
                    for m,k in zip(ctx,('context','jepa')): masks[k][region(*pos)]=contextual(m,im,pc,pos,a.device)
                for k,mask in masks.items(): w.writerow([rec['id'],k,*totals(mask,gt),sum(bool(v) for v in actions),''])
                f.flush()
                print(split,rec['id'],flush=True)
if __name__=='__main__': main()
