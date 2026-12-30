"""008: compare 0, 1 and 2 separated sphere models in synthetic scenes."""
import argparse
import hashlib
import json
import platform
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement, permutations
from pathlib import Path
from collections import defaultdict
from benchmark import np, scipy, least_squares, save
from background import projector
from models import MAT, TONES, sphere, receivers, real

LOW=[-32,-32,35,2]
HIGH=[32,32,110,9]
CONFIGS=[()]+[(s,) for s in MAT]+list(combinations_with_replacement(MAT,2))


def predict(pts,objects):
    z=np.zeros((len(pts),2),dtype=complex)
    for x,y,h,r,s in objects:
        z+=sphere([x,y,h],r,s,pts,TONES)/np.sqrt(2)
    return z


def scene(seed):
    rng=np.random.default_rng(8000+seed)
    count=seed%3
    objects=[]
    for j in range(count):
        while True:
            pos=rng.uniform([-21,-21,45],[21,21,90])
            if not objects or np.linalg.norm(pos-objects[0][:3])>=30:
                break
        objects.append([*pos,rng.uniform(3.5,6.5),float(rng.choice(MAT))])
    return objects


def candidates(observed,pts,P,sigma,starts):
    size=4*np.linalg.matrix_rank(P)
    def cost(err):
        return real(P@err)/sigma
    for metals in CONFIGS:
        n=len(metals)
        if n==0:
            v=cost(observed)
            yield (float(v@v),[],0)
            continue
        def unpack(p):
            return [[*p[4*i:4*i+4],m] for i,m in enumerate(metals)]
        def loss(p):
            e=cost(predict(pts,unpack(p))-observed)
            if n==2:
                # Soft exclusion during optimization, hard check after fitting.
                violation=max(0.,24.-np.linalg.norm(p[:3]-p[4:7]))
                e=np.r_[e,100*violation]
            return e
        best=(float('inf'),[],0)
        rejected=0
        for start in starts:
            fit=least_squares(loss,start[:4*n],bounds=(LOW*n,HIGH*n),
                       x_scale=[20,20,40,3]*n,max_nfev=140)
            q=fit.x
            if not fit.success or (n==2 and np.linalg.norm(q[:3]-q[4:7])<23.999):
                rejected+=1
                continue
            obj=unpack(q)
            err=cost(predict(pts,obj)-observed)
            score=float(err@err+4*n*np.log(size))
            if score<best[0]:
                best=(score,obj,0)
        yield best[0],best[1],rejected


def evaluate(truth,pred):
    if len(truth)!=len(pred):
        return None,False
    if not truth:
        return None,True
    def distances(order):
        return [np.linalg.norm(np.subtract(t[:3],q[:3])) for t,q in zip(truth,order)]
    order=min(permutations(pred),key=lambda v:sum(x*x for x in distances(v)))
    return float(max(distances(order))),all(t[4]==q[4] for t,q in zip(truth,order))


def run(seed,small):
    pts=receivers(12)
    truth=scene(seed)
    rng=np.random.default_rng(9000+seed)
    def noise():
        return rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
    e,ref=noise(),noise()
    x,y=pts[:,0,None]/40,pts[:,1,None]/40
    phi=rng.uniform(0,2*np.pi)
    bg=1e-5*(1+.2j)*(.35+x*np.cos(phi)+y*np.sin(phi)+.5*(x*x-y*y))
    signal=predict(pts,truth)
    starts=[rng.uniform([-22,-22,44,3]*2,[22,22,94,7]*2)
            for _ in range(2 if small else 5)]
    rows=[]
    for sigma in ([1e-6] if small else [1e-7,1e-6]):
        obs=signal+bg+sigma*e
        for method in ('stable','drift','plane'):
            P=projector(pts,'plane' if method=='plane' else 'raw')
            adjusted=obs if method=='plane' else obs-((1 if method=='stable' else .9)*bg+sigma*ref)
            sd=sigma if method=='plane' else np.sqrt(2)*sigma
            fits=list(candidates(adjusted,pts,P,sd,starts))
            scores=[min(s for (s,_,_),config in zip(fits,CONFIGS) if len(config)==n)
                    for n in range(3)]
            winner=min(fits,key=lambda t:t[0])[1]
            error,matched=evaluate(truth,winner)
            rows.append(dict(seed=seed,truth=truth,prediction=winner,n=len(truth),
                       estimated=len(winner),noise=sigma,method=method,
                       count_ok=int(len(winner)==len(truth)),metals_ok=int(matched),
                       max_error_mm=error,
                       joint=int(matched and (error is None or error<=1)),
                       rejected_starts=sum(f[2] for f in fits),
                       missing_configs=sum(not np.isfinite(f[0]) for f in fits),
                       scores=[s if np.isfinite(s) else None for s in scores]))
    return rows


def worker(job):
    out,seed,small=job
    path=out/f'seed-{seed}.json'
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(run(seed,small),allow_nan=False))
        tmp.replace(path)
    return json.loads(path.read_text())


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['method'],r['noise'],r['n']].append(r)
    for (method,sigma,n),group in sorted(groups.items()):
        errors=[r['max_error_mm'] for r in group if r['max_error_mm'] is not None]
        yield dict(method=method,noise=sigma,actual=n,trials=len(group),
                   **{f'pred_{k}':sum(r['estimated']==k for r in group) for k in range(3)},
                   **{k:sum(r[k] for r in group) for k in ('count_ok','metals_ok','joint')},
                   complete_joint=sum(r["joint"] for r in group if not r["missing_configs"]),
                   incomplete=sum(r['missing_configs']>0 for r in group),
                   median_worst_mm=np.median(errors) if errors else '')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['quick','full'])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    small=args.mode=='quick'
    out=args.out or Path('results')/('008-'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'manifest.json'
    spec=dict(mode=args.mode,python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,sha256=hashlib.sha256(b''.join(Path(__file__).with_name(name).read_bytes()
        for name in ('benchmark.py','models.py','background.py','count.py'))).hexdigest())
    if path.exists() and json.loads(path.read_text())!=spec:p.error('Changed environment, use --out')
    path.write_text(json.dumps(spec,indent=2))
    rows=[]
    total=3 if small else 120
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,block in enumerate(pool.map(worker,[(out,s,small) for s in range(total)]),1):
            rows.extend(block)
            print(f'{i}/{total} scenes including resumed',flush=True)
    save(out/'fits.csv',rows)
    save(out/'summary.csv',list(summarize(rows)))
    with zipfile.ZipFile(out/'008.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('manifest.json','summary.csv','fits.csv'):z.write(out/name,name)
    print(out/'008.zip')


if __name__=='__main__':
    main()
