"""Run from the selective-refinement-segmentation repository root."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from selective_seg.cli import apply_calibration
from selective_seg.data import load_config, read_manifest, read_sample
from selective_seg.engine import Pipeline, resize_long, sync, tiles

# h,w in native pixels; encoded h,w
VIEWS = [(200,200,200,200),(120,320,96,160),(320,120,160,96),
         (400,400,160,160),(500,500,160,160),(240,640,96,160),
         (640,240,160,96),(800,800,128,128),(1200,1200,128,128)]

def crop(im, y, x, view):
    h,w,oh,ow = view
    rows = (torch.arange(h)+y-h//2).clamp(0,im.shape[-2]-1)
    cols = (torch.arange(w)+x-w//2).clamp(0,im.shape[-1]-1)
    patch = im[:,rows[:,None],cols]
    return F.interpolate(patch[None],(oh,ow),mode='bilinear',align_corners=False,antialias=True)

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),
                                 nn.Conv2d(16,16,3,padding=1),nn.ReLU())
        self.head = nn.Conv2d(34,2,1)

    def forward(self,im,pc,y,x,views,device):
        local = self.enc(crop(im,y,x,VIEWS[0]).to(device))
        evidence = torch.zeros_like(local[:,:,:1,:1])
        if views:
            evidence = torch.stack([self.enc(crop(im,y,x,v).to(device)).mean((2,3),keepdim=True)
                                    for v in views]).mean(0)
        prior = crop(pc,y,x,VIEWS[0]).to(device).clamp_min(1e-7).log()
        return prior+self.head(torch.cat((local,evidence.expand_as(local),prior),1))

def entropy(pc):
    return -(pc*pc.clamp_min(1e-7).log()).sum(0)/math.log(2)

def signal(method,im,pc,scout,size,device):
    if method=='entropy': return entropy(pc)
    if method=='cnn':
        return scout(im[None].to(device))[0,0].detach().cpu()
    if method=='residual':
        small=resize_long(im[None],size)
        return (im-F.interpolate(small,im.shape[-2:],mode='bilinear',align_corners=False)[0]).abs().mean(0)
    import cv2
    gray=cv2.cvtColor((im.permute(1,2,0).clamp(0,1).numpy()*255).astype('uint8'),cv2.COLOR_RGB2GRAY)
    if method=='canny': return torch.from_numpy(cv2.Canny(gray,100,200)).float()
    return torch.from_numpy(cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--max-images',type=int,default=15)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--lower',type=float,default=.15)
    p.add_argument('--upper',type=float,default=.55)
    p.add_argument('--fraction',type=float,default=.31)
    a=p.parse_args()
    if not 0<=a.lower<a.upper<=1 or not 0<a.fraction<=1: p.error('invalid thresholds or fraction')
    import cv2
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg=load_config(a.run/'config.json')
    if cfg['classes']!=2: raise ValueError('Expected binary Inria config')
    cfg=apply_calibration(cfg,a.run/'calibration.json',a.run)
    pipe=Pipeline.from_run(cfg,a.run,a.device,need_selector=True)
    data=read_manifest(a.run/'manifest.json')
    parts={k:[r for r in data if r['split']==k] for k in ('train','selector','val')}
    if not all(parts.values()): raise ValueError('Missing train, selector or val split')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'settings.json').write_text(json.dumps(vars(a),default=str))
    reader=Reader().to(a.device)
    scout=nn.Sequential(nn.Conv2d(3,8,5,stride=2,padding=2),nn.ReLU(),nn.Conv2d(8,1,1)).to(a.device)
    opt=torch.optim.Adam(reader.parameters(),lr=.001)
    sop=torch.optim.Adam(scout.parameters(),lr=.001)
    arms={'local':[], 'large':[VIEWS[4]], 'nine':VIEWS[1:]}
    for stage in ('train','selector'):
        for step in range(a.steps):
            if step%8==0:
                im,gt=read_sample(random.choice(parts[stage]),cfg)
                with torch.no_grad(): pc=pipe.overview(im)[0][0]
            H,W=gt.shape
            y=random.randrange(100,H-100)
            x=random.randrange(100,W-100)
            target=gt[y-100:y+100,x-100:x+100]
            if stage=='train':
                logits=reader(im,pc,y,x,random.choice(list(arms.values())),a.device)
                loss=F.cross_entropy(logits,target[None].long().to(a.device),ignore_index=cfg['ignore_index'])
                opt.zero_grad()
                loss.backward()
                opt.step()
            else:
                with torch.no_grad():
                    corrected=(reader(im,pc,y,x,[],a.device).argmax(1)[0].cpu()==1)&(target==1)&(pc.argmax(0)[y-100:y+100,x-100:x+100]==0)
                pred=scout(crop(im,y,x,VIEWS[0]).to(a.device))
                label=F.max_pool2d(corrected.float()[None,None],2).to(a.device)
                loss=F.binary_cross_entropy_with_logits(pred,label,pos_weight=pred.new_tensor(8.))
                sop.zero_grad()
                loss.backward()
                sop.step()
            if step%50==0: print(stage,step,float(loss.detach()),flush=True)
    torch.save({'reader':reader.state_dict(),'scout':scout.state_dict()},a.output/'anchors.pt')
    reader.eval()
    scout.eval()
    with torch.inference_mode(), (a.output/'images.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['id','mode','intersection','union','seconds','low','high'])
        for rec in parts['val'][:a.max_images]:
            im,gt=read_sample(rec,cfg)
            modes=['coarse','coarse_1.5x','selective','low','high']+[m+'/local' for m in ('center','random','entropy','sobel','canny','residual','cnn')]+['entropy/'+m for m in ('large','nine','cascade')]
            for mode in modes:
                sync(a.device)
                start=time.perf_counter()
                low=high=0
                if '/' not in mode:
                    if mode=='coarse_1.5x':
                        old=pipe.cfg['coarse_size']
                        try:
                            pipe.cfg['coarse_size']=round(old*1.5)
                            mask=pipe.overview(im)[0][0].argmax(0)
                        finally: pipe.cfg['coarse_size']=old
                    else:
                        mask,d=pipe.predict(im,mode,diagnostics=False)
                        low=sum(v==1 for v in d['final_actions'])
                        high=sum(v==2 for v in d['final_actions'])
                else:
                    method,arm=mode.split('/')
                    pc=pipe.overview(im)[0][0]
                    ent=entropy(pc)
                    mask=pc.argmax(0)
                    scores=signal('entropy' if method in ('center','random') else method,im,pc,scout,cfg['coarse_size'],a.device)
                    if method=='cnn': scores=F.interpolate(scores[None,None],gt.shape,mode='bilinear',align_corners=False)[0,0]
                    grid=tiles(*gt.shape,cfg['tile_size'])
                    ordered=sorted(grid,key=lambda t:float(ent[t[0]:t[0]+t[2],t[1]:t[1]+t[3]].mean()),reverse=True)
                    rng=random.Random(str(rec['id'])+str(a.seed))
                    for y,x,h,w in ordered[:math.floor(len(grid)*a.fraction)]:
                        if min(h,w)<200: continue
                        # Smooth scores over a neighborhood before selecting a peak.
                        s=scores[y+100:y+h-99,x+100:x+w-99]
                        pooled=F.avg_pool2d(s[None,None],15,1,7,count_include_pad=False)[0,0]
                        dy,dx=divmod(int(pooled.argmax()),s.shape[1])
                        cy,cx=y+100+dy,x+100+dx
                        if method=='center': cy,cx=y+h//2,x+w//2
                        if method=='random': cy,cx=rng.randint(y+100,y+h-100),rng.randint(x+100,x+w-100)
                        sl=(slice(cy-100,cy+100),slice(cx-100,cx+100))
                        if arm=='cascade':
                            uncertainty=float(ent[sl].mean())
                            if uncertainty<a.lower: continue
                            local=crop(im,cy,cx,(200,200,100,100))
                            prior=crop(pc,cy,cx,(200,200,100,100))
                            z=pipe.low(local.to(a.device),prior.to(a.device))['logits']
                            z=F.interpolate(z.float(),(200,200),mode='bilinear',align_corners=False)
                            low+=1
                            if float(entropy(z.softmax(1)[0]).mean())<a.upper:
                                mask[sl]=z.argmax(1)[0].cpu()
                                continue
                        z=reader(im,pc,cy,cx,arms.get(arm,VIEWS[1:]),a.device)
                        mask[sl]=z.argmax(1)[0].cpu()
                        high+=1
                sync(a.device)
                elapsed=time.perf_counter()-start
                valid=gt!=cfg['ignore_index']
                writer.writerow([rec['id'],mode,int(((mask==1)&(gt==1)).sum()),int((((mask==1)|(gt==1))&valid).sum()),elapsed,low,high])
                f.flush()
            print('validated',rec['id'],flush=True)
if __name__=='__main__': main()
