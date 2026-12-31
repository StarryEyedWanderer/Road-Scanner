"""010: held-out finite-element geometries versus the 009 sphere estimator."""
import zipfile
import hashlib
import platform
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from count import np, scipy, save, predict, candidates, receivers, evaluate


def load_field(out,name,metal,level):
    def read(f):
        obs=json.loads((out/f'{name}-{metal}-{f}-{level}.json').read_text())['field']
        a=np.array(obs).reshape(-1,12,2)
        return a[:,:,0]+1j*a[:,:,1]
    return np.stack([read(500),read(5000)],axis=-1)/np.sqrt(2)


def score(obs,sd,starts):
    fits=list(candidates(obs,receivers(12),np.eye(12),sd,starts))
    best,pred,_=min(fits,key=lambda t:t[0])
    return dict(pred=pred,score=best,missing=sum(not np.isfinite(s) for s,_,_ in fits),
                alternatives=[s if np.isfinite(s) else None for s,_,_ in fits])


def jobs(out,spec):
    small=spec['quick']
    for metal in (['6061'] if small else ['6061','C110']):
        for name in (['sphere','block'] if small else ['sphere','block','L_flat','L_edge']):
            if name!='sphere':
                fine=load_field(out,name,metal,0 if small else 2)
                medium=None if small else load_field(out,name,metal,1)
            for i,c in enumerate(spec['centers']):
                truth=[[*c,(384*3/(4*np.pi))**(1/3),25. if metal=='6061' else 58.]]
                if name=='sphere':
                    signal=predict(receivers(12),truth)
                    change=None
                else:
                    signal=fine[i]
                    change=None if small else float(np.linalg.norm(signal-medium[i])/np.linalg.norm(signal))
                for rep in range(1 if small else 4):
                    yield out,name,metal,i,truth,rep,signal,change


def job(args):
    out,name,metal,i,truth,rep,signal,change=args
    path=out/f'fit-{name}-{metal}-{i}-{rep}.json'
    if path.exists():return json.loads(path.read_text())
    rng=np.random.default_rng(10100+10*i+rep)
    starts=[rng.uniform([-22,-22,44,3]*2,[22,22,94,7]*2) for _ in range(5)]
    starts += [np.roll(s,4) for s in starts]
    noise=(rng.normal(size=(12,2))+1j*rng.normal(size=(12,2)))
    rows=[]
    for sd in (1e-7,1e-6):
        result=score(signal+sd*noise,sd,starts)
        pred=result['pred']
        err,matched=evaluate(truth,pred)
        rows.append(dict(shape=name,metal=metal,center=i,rep=rep,noise=sd,mesh_change=change,
                         n=len(pred),matched=int(matched),error_mm=err,
                         joint=int(matched and err<=1),**result))
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,allow_nan=False))
    tmp.replace(path)
    return json.loads(path.read_text())


def main(out,workers):
    spec=json.loads((out/'physics.json').read_text())
    meta=out/'fit-meta.json'
    cfg=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
             sha256=hashlib.sha256(b''.join(Path(__file__).with_name(p).read_bytes()
                  for p in ('transfer.py','models.py','benchmark.py','count.py','background.py'))).hexdigest())
    if meta.exists() and json.loads(meta.read_text())!=cfg:raise RuntimeError('Use a fresh output directory')
    meta.write_text(json.dumps(cfg,indent=2))
    todo=list(jobs(out,spec))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,block in enumerate(pool.map(job,todo),1):
            rows.extend(block)
            print(i,'/',len(todo),'including resumed',flush=True)
    grouped=defaultdict(list)
    for r in rows:grouped[r['shape'],r['metal'],r['noise']].append(r)
    summary=[]
    for (shape,metal,sd),group in sorted(grouped.items()):
        summary.append(dict(shape=shape,metal=metal,noise=sd,total=len(group),
            **{f'pred_{n}':sum(r['n']==n for r in group) for n in range(3)},
            matched=sum(r['matched'] for r in group),joint=sum(r['joint'] for r in group),
            complete_joint=sum(r['joint'] for r in group if not r['missing']),
            incomplete=sum(r['missing']>0 for r in group)))
    save(out/'fits.csv',rows)
    save(out/'summary.csv',summary)
    with zipfile.ZipFile(out/'010.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in ('.csv','.json') and not p.name.startswith('fit-'):
                z.write(p,p.name)
        z.write(meta,meta.name)
    print(out/'010.zip')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
