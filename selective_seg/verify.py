"""Offline paired evaluation. Run python -m selective_seg.verify FOLD."""
import sys,json,joblib
from pathlib import Path
import numpy as np
import fcntl
from sklearn.linear_model import LogisticRegression
import fcntl
from sklearn.ensemble import ExtraTreesRegressor
from .context_study import Pipeline,load_segmenter,read_sample,tiles,counts,score
from .iou_gate import choose,total
from .primary import compare

def run(f):
 s=json.loads((f/'protocol.json').read_text())
 cfg=s['config']
 c=cfg['classes']
 out=f/'verification'
 out.mkdir(exist_ok=True)
 lock=(out/"lock").open("a")
 fcntl.flock(lock,fcntl.LOCK_EX)
 rng=np.random.default_rng(cfg['seed'])
 def load(stage):
    return load_segmenter(f/(stage+'.pt'),cfg,stage,'cuda')[0]
 coarse=load('coarse')
 pipes=[Pipeline(cfg,coarse,None,load(stage),device='cuda') for stage in ('free','high')]
 def data(role):
    for i,r in enumerate(s['records']):
        if r['split']!=role:continue
        with np.load(f/f'{i}.npz') as z:
            yield i,r,z['x'],z['cm']
 def pairs(r):
    im,y=read_sample(r,cfg)
    pc,_=pipes[0].overview(im)
    for j,tile in enumerate(tiles(*y.shape,cfg['tile_size'])):
        u,v,h,w=tile
        p=pc[0,:,u:u+h,v:v+w].numpy()
        a=p.argmax(0)
        truth=np.asarray(y)[u:u+h,v:v+w]
        for k,pipe in enumerate(pipes,1):
            q=pipe.refine(im,pc,tile,2,return_details=True)['probabilities'][0].numpy()
            b=q.argmax(0)
            d=a!=b
            yield j,k,a,b,truth,d,np.column_stack((p[:,d].T,q[:,d].T))
 samples=[[],[]]
 X=[];M=[]
 for i,r,x,m in data('selector'):
    X.append(x);M.append(m)
    path=out/f'pairs-{i}.npz'
    if not path.exists():
        rows=[[],[]]
        for j,k,a,b,y,d,z in pairs(r):
            valid=np.flatnonzero((y[d]>=0)&(y[d]<c))
            idx=rng.choice(valid,min(len(valid),512),replace=False)
            rows[k-1].append(np.column_stack((z[idx],y[d][idx])))
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**{str(k):np.vstack(v).astype('f') for k,v in enumerate(rows)})
        tmp.replace(path)
    with np.load(path) as z:
        for k in range(2):samples[k].append(z[str(k)])
 models=[]
 for rows in samples:
    z=np.vstack(rows)
    truth=z[:,-1]
    gain=(z[:,c:2*c].argmax(1)==truth).astype(int)-(z[:,:c].argmax(1)==truth)
    keep=gain!=0
    models.append(LogisticRegression(max_iter=300).fit(z[keep,:-1],gain[keep]>0))
 base=np.vstack(M)[:,0].sum(0)
 m=np.vstack(M)
 target=score(base+m[:,1:3]-m[:,:1])-score(base)
 controller=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=8,random_state=cfg['seed']).fit(np.vstack(X),target)
 joblib.dump((models,controller),out/'models.joblib')
 test=list(data('test'))
 x=np.stack([r[2] for r in test])
 cm=np.stack([r[3] for r in test])
 verified=cm.copy()
 for n,(i,r,_,_) in enumerate(test):
    path=out/f'test-{i}.npy'
    if not path.exists():
        for j,k,a,b,y,d,z in pairs(r):
            if not np.array_equal(counts(y,b,c),cm[n,j,k]):raise ValueError('checkpoint mismatch')
            pred=a.copy()
            if len(z):pred[d]=np.where(models[k-1].predict(z),b[d],a[d])
            verified[n,j,k]=counts(y,pred,c)
        tmp=path.with_suffix('.tmp.npy')
        np.save(tmp,verified[n]);tmp.replace(path)
    verified[n]=np.load(path)
    print('verified',i,flush=True)
 def predict(model):return model.predict(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:2],2)
 old=predict(joblib.load(f/'gate.joblib'))
 new=predict(controller)
 report={}
 ids=[r[1]['id'] for r in test]
 for frac in [.1,.2,.3,.5]:
    k=max(1,round(frac*x.shape[1]))
    fixed=choose(old,k)
    adaptive=choose(new,k,True)
    entropy=choose(x[:,:,:1],k)
    results={}
    for name,mat,actions in [('gate',cm,fixed),('verified',verified,fixed),('entropy_free',cm,entropy),('entropy_context',cm,2*entropy),('trees_fixed',verified,choose(new,k)),('adaptive',cm,adaptive),('combined',verified,adaptive)]:
        results[name]=mat[np.arange(len(x))[:,None],np.arange(x.shape[1]),actions].sum(1)
    if frac==.2:
        for name in ['rue','isdnet']:
            path=f/'official'/name/'paired.npz'
            if path.exists():
                with np.load(path) as z:
                    assert z['ids'].tolist()==ids and np.array_equal(z['gate'],results['gate'])
                    results[name]=z['external']
    from .official import metrics
    report[frac]={name:dict(iou=float((metrics if name in ('rue','isdnet') else score)(a.sum(0))),combined_minus_method=compare(results['combined'][None],a[None]) if c==2 or a.shape[-1]==7 else compare(results['combined'][None],np.pad(a,((0,0),(1,0),(1,0)))[None])) for name,a in results.items()}
    np.savez(out/f'paired-{frac}.npz',ids=ids,calls=(adaptive>0).sum(1),**results)
 (out/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
