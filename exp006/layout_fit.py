"""016. Nonlinear blind sphere fits on fresh positions with fixed sensor budgets."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import csv, hashlib, json, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import permutations
import scipy
from scipy.optimize import least_squares
from layout import np, layout, scenes, R
from models import response, TONES, real, kernel, sphere

CONFIG=[(),(25,),(58,),(25,25),(25,58),(58,58)]
AMP={m:response(R,m,TONES)/np.sqrt(2) for m in [25,58]}


def derivative(x,pts,m):
    v=pts-x
    q=(v*v).sum(axis=1,keepdims=True)
    z=v[:,2:3]
    g=1.5*((5*z*z/q-1)*v-2*z*np.array([0,0,1]))/q**2.5
    a=(g[:,None,:]*AMP[m][None,:,None]).reshape(-1,3)
    return np.vstack([a.real,a.imag])


def fit(y,pts,sd,starts):
    scores=[float(np.sum(abs(y/sd)**2))]
    positions=[[]]
    for metals in CONFIG[1:]:
        n=len(metals)
        def residual(x):
            obs=sum(kernel(p,pts)[:,2,None]*AMP[m] for p,m in zip(x.reshape(n,3),metals))
            return real(obs-y)/sd
        def jac(x):
            return np.hstack([derivative(p,pts,m) for p,m in zip(x.reshape(n,3),metals)])/sd
        best=np.inf
        pos=[]
        for start in starts:
            s=least_squares(residual,start[:3*n],jac=jac,bounds=(-30,30),max_nfev=150)
            if not s.success:continue
            if n==2 and np.linalg.norm(s.x[:3]-s.x[3:])<12:continue
            val=2*s.cost+3*n*np.log(48)
            if val<best:
                best=val
                pos=s.x.reshape(n,3).tolist()
        scores.append(float(best) if np.isfinite(best) else None)
        positions.append(pos)
    j=min((i for i,v in enumerate(scores) if v is not None),key=scores.__getitem__)
    return CONFIG[j],positions[j],scores


def batch(i):
    rng=np.random.default_rng(16000+i)
    metals=CONFIG[i%6]
    x=next(scenes(26000+i,1))[:len(metals)]
    if len(metals)==1:x=rng.uniform(-18,18,(1,3))
    noise=rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
    a=rng.uniform(-22,22,(4,6))
    starts=np.vstack([a,np.roll(a,3,axis=1)])
    rows=[]
    for name in ['cap','opposed','surround']:
        for d in [70,140,280]:
            pts=layout(name,d)
            sig=sum(sphere(p,R,m,pts) for p,m in zip(x,metals))/np.sqrt(2)
            for sd in [1e-7,1e-6]:
                pred,pos,scores=fit(sig+sd*noise,pts,sd,starts)
                err=None
                if pred==metals:
                    err=min(max([float(np.linalg.norm(x[j]-pos[k])) for j,k in enumerate(order)]+[0.])
                            for order in permutations(range(len(pred)))
                            if tuple(pred[k] for k in order)==metals)
                rows.append(dict(scene=i,layout=name,radius=d,sd=sd,n=len(metals),truth=metals,
                                 centers=x.tolist(),count=len(pred),pred=pred,positions=pos,
                                 error_mm=err,exact=int(err is not None and err<=1),
                                 missing=scores.count(None),true_missing=int(scores[i%6] is None),scores=scores))
    return rows


def main(workers,quick):
    out=Path('results')/('016-quick' if quick else '016-full')
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
             sha256=hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes()
                 for f in ('layout_fit.py','layout.py','models.py'))).hexdigest())
    meta=out/'metadata.json'
    if meta.exists() and json.loads(meta.read_text())!=cfg:raise RuntimeError('Move prior results first')
    meta.write_text(json.dumps(cfg))
    ids=range(6 if quick else 96)
    paths=[out/f'{i}.json' for i in ids]
    todo=[i for i in ids if not paths[i].exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,(i,r) in enumerate(zip(todo,pool.map(batch,todo)),1):
            tmp=paths[i].with_suffix('.tmp')
            tmp.write_text(json.dumps(r,allow_nan=False))
            tmp.replace(paths[i])
            print(j,'/',len(todo),'new batches',flush=True)
    rows=[r for path in paths for r in json.loads(path.read_text())]
    with (out/'fits.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with zipfile.ZipFile(out/'016.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (meta,out/'fits.csv'):z.write(p,p.name)
    print(out/'016.zip')


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ['quick','full']:
        sys.exit('Usage: layout_fit.py quick|full workers')
    main(int(sys.argv[2]),sys.argv[1]=='quick')
