"""Compare full-tile gain predictors at a fixed number of frozen high calls."""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_models(features, changes, coarse_counts):
    ref = coarse_counts[0] / coarse_counts[1]
    weights = np.array([1., -ref])
    positive = changes @ weights > 0
    classifier = LogisticRegression() if np.unique(positive).size == 2 else DummyClassifier()
    models = {
        'logistic': make_pipeline(StandardScaler(), classifier).fit(features, positive),
        'linear': make_pipeline(StandardScaler(), Ridge()).fit(features, changes),
        'trees': MultiOutputRegressor(GradientBoostingRegressor(
            max_depth=2, n_estimators=40, random_state=11)).fit(features, changes)
    }
    return models, weights


def rank(method, features, models, weights):
    if method == 'entropy':
        scores = features[:, 0]
    elif method == 'logistic':
        model = models[method]
        scores = model.predict_proba(features) @ model.classes_.astype(float)
    else:
        scores = models[method].predict(features) @ weights
    return np.argsort(-scores, kind='stable')


def counts(pred, truth, ignore):
    valid = truth != ignore
    return np.array([int(((pred == 1) & (truth == 1)).sum()),
                     int((((pred == 1) | (truth == 1)) & valid).sum())])


def describe(im, pc, grid, size, detailed):
    import torch
    from torch.nn import functional as F
    from selective_seg.engine import resize_long
    p = pc[0, 1].numpy()
    entropy = -(p*np.log(np.maximum(p,1e-8))+(1-p)*np.log(np.maximum(1-p,1e-8)))
    if detailed:
        small = resize_long(im[None], size)
        restored = F.interpolate(small, im.shape[-2:], mode='bilinear', align_corners=False)
        detail = (im-restored[0]).abs().mean(0)[None,None]
    rows = []
    for y,x,h,w in grid:
        e = entropy[y:y+h,x:x+w]
        row = [e.mean()]
        if detailed:
            flat = e.ravel()
            k = max(1, math.ceil(.05*len(flat)))
            fg = p[y:y+h,x:x+w] >= .5
            edges = np.count_nonzero(fg[1:] != fg[:-1])+np.count_nonzero(fg[:,1:] != fg[:,:-1])
            cells = F.adaptive_avg_pool2d(detail[:,:,y:y+h,x:x+w],(8,8))
            row.extend([np.partition(flat,-k)[-k:].mean(),fg.mean(),edges/fg.size,
                        float(cells.flatten().topk(4).values.mean()), h*w])
        rows.append(row)
    return np.asarray(rows)


def neighborhoods(features, grid):
    """Center-aligned 3x3 neighborhoods, with explicit missing-neighbor flags."""
    ys = sorted({t[0] for t in grid})
    xs = sorted({t[1] for t in grid})
    lookup = {(ys.index(t[0]),xs.index(t[1])):i for i,t in enumerate(grid)}
    result = np.zeros((len(grid),9,features.shape[1]+1),dtype=np.float32)
    for (r,c),i in lookup.items():
        for pos,(dr,dc) in enumerate(( (a,b) for a in (-1,0,1) for b in (-1,0,1) )):
            j = lookup.get((r+dr,c+dc))
            if j is not None:
                result[i,pos,:-1] = features[j]
                result[i,pos,-1] = 1
    return result


def transformer_model(width):
    import torch
    from torch import nn
    class LocalGain(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(width,32)
            self.position = nn.Parameter(torch.randn(1,9,32)*.02)
            self.layer = nn.TransformerEncoderLayer(32,4,64,dropout=.1,batch_first=True)
            self.output = nn.Linear(32,2)

        def forward(self,x):
            encoded = self.layer(self.input(x)+self.position,src_key_padding_mask=x[:,:,-1]==0)
            return self.output(encoded[:,4])
    return LocalGain()


def main():
    import torch
    from selective_seg.engine import Pipeline, tiles, sync
    from selective_seg.data import read_manifest, load_config, read_sample
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--passes', type=int, default=3)
    a = parser.parse_args()
    cfg = load_config(a.run/'config.json')
    if cfg['classes'] != 2 or a.passes < 1:
        raise ValueError('Expected binary config and positive passes')
    records = read_manifest(a.run/'manifest.json')
    fit = [r for r in records if r['split']=='selector']
    val = [r for r in records if r['split']=='val'][:15]
    if not fit or not val:
        raise ValueError('Missing selector or validation split')
    pipe = Pipeline.from_run(cfg,a.run,torch.device('cuda'),need_selector=False)
    size = round(1.5*cfg['coarse_size'])
    pipe.cfg['coarse_size'] = size
    ignore = cfg['ignore_index']
    a.out.mkdir(parents=True,exist_ok=False)
    features, changes, windows = [], [], []
    baseline = np.zeros(2,dtype=np.int64)
    with torch.inference_mode():
        for rec in fit:
            im,gt = read_sample(rec,cfg)
            pc,_ = pipe.overview(im)
            coarse = pc.argmax(1)[0]
            baseline += counts(coarse,gt,ignore)
            grid = tiles(*gt.shape,cfg['tile_size'])
            tile_features = describe(im,pc,grid,size,True)
            features.extend(tile_features)
            windows.extend(neighborhoods(tile_features,grid))
            for tile in grid:
                y,x,h,w = tile
                sl = np.s_[y:y+h,x:x+w]
                high = pipe.refine(im,pc,tile,2)
                changes.append(counts(high,gt[sl],ignore)-counts(coarse[sl],gt[sl],ignore))
            print('fit targets',rec['id'],flush=True)
        models,weights = fit_models(np.asarray(features),np.asarray(changes),baseline)
        joblib.dump((models,weights),a.out/'selectors.joblib')
    # Leave inference_mode for fitting the neural policy.
    torch.manual_seed(11)
    X = np.array(windows)
    Y = np.asarray(changes,dtype=np.float32)
    flat = X.reshape(len(X),-1)
    neighbor_linear = make_pipeline(StandardScaler(),Ridge()).fit(flat,Y)
    scaler = StandardScaler().fit(np.asarray(features))
    def normalize(w):
        z = w.copy()
        z[:,:,:-1] = ((z[:,:,:-1]-scaler.mean_)/scaler.scale_)*z[:,:,-1:]
        return torch.from_numpy(z).to(pipe.device)
    tx = normalize(X)
    yscale = Y.std(axis=0).clip(1.)
    ymean = Y.mean(axis=0)
    ty = torch.tensor((Y-ymean)/yscale,device=pipe.device)
    net = transformer_model(X.shape[-1]).to(pipe.device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.001)
    for epoch in range(5):
        net.train()
        for batch in torch.randperm(len(tx),device=pipe.device).split(64):
            loss = torch.nn.functional.mse_loss(net(tx[batch]),ty[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print('transformer epoch',epoch+1,flush=True)
    net.eval()
    torch.save(net.state_dict(),a.out/'transformer.pt')
    joblib.dump((scaler,ymean,yscale,neighbor_linear),a.out/'neighbor_fit.joblib')
    with torch.inference_mode():
        arms = [(m,b) for m in ['entropy',*models,'neighbor_linear','transformer'] for b in (.1,.2,.31)]
        arms += [('coarse',0.),('high',1.)]
        totals = {}
        with (a.out/'images.csv').open('x') as f:
            wri = csv.writer(f)
            wri.writerow(['id','pass','method','budget','calls','intersection','union','seconds'])
            for i,rec in enumerate(val):
                im,gt = read_sample(rec,cfg)
                grid = tiles(*gt.shape,cfg['tile_size'])
                if i==0:
                    warm,_ = pipe.overview(im)
                    pipe.refine(im,warm,grid[0],2)
                    del warm
                for rep in range(a.passes):
                    random.Random(11+100*i+rep).shuffle(arms)
                    for method,b in arms:
                        sync(pipe.device)
                        start = time.perf_counter()
                        pc,_ = pipe.overview(im)
                        mask = pc.argmax(1)[0]
                        k = math.floor(b*len(grid))
                        order = range(k)
                        if 0<b<1:
                            X = describe(im,pc,grid,size,method!='entropy')
                            if method in ('transformer','neighbor_linear'):
                                patches = neighborhoods(X,grid)
                                if method == 'transformer':
                                    delta = net(normalize(patches)).cpu().numpy()*yscale+ymean
                                else:
                                    delta = neighbor_linear.predict(patches.reshape(len(grid),-1))
                                order = np.argsort(-(delta@weights),kind='stable')[:k]
                            else:
                                order = rank(method,X,models,weights)[:k]
                        for j in order:
                            y,x,h,w = grid[j]
                            mask[y:y+h,x:x+w] = pipe.refine(im,pc,grid[j],2)
                        sync(pipe.device)
                        elapsed = time.perf_counter()-start
                        intersection,union = counts(mask,gt,ignore)
                        wri.writerow([rec['id'],rep,method,b,k,intersection,union,elapsed])
                        f.flush()
                        v = totals.setdefault((method,b),[0,0,0.,0])
                        if rep==0:
                            v[0]+=intersection
                            v[1]+=union
                        v[2]+=elapsed
                        v[3]+=1
                print('validated',rec['id'],flush=True)
        with (a.out/'summary.csv').open('x') as f:
            writer=csv.writer(f)
            writer.writerow(['method','budget','building_iou_pct','mean_ms'])
            for (m,b),(inter,union,sec,n) in sorted(totals.items()):
                writer.writerow([m,b,100*inter/union if union else float('nan'),1000*sec/n])

if __name__=='__main__':
    main()
