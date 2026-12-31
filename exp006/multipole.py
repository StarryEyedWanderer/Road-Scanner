"""014. Blind quadrupole zero/one/two catalog fit on 010 fields. Pair fields are additive."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement, permutations
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from catalog import np, json, csv, zipfile, sys, Path, fields, real, least_squares
from paircheck import basis, train_pair

FOLDS=[(0,3),(1,2),(1,3),(2,3)]


def solve(y,sd,lib,starts):
    best=(float(np.sum(abs(y/sd)**2)),(),[])
    unavailable=[]
    for n in (1,2):
        for keys in combinations_with_replacement(lib,n):
            amps=[lib[k] for k in keys]
            def residual(x):
                pts=x.reshape(n,3)
                e=real(sum(basis(p)@a for p,a in zip(pts,amps))-y)/sd
                if n==2:
                    e=np.r_[e,100*max(0,24-np.linalg.norm(pts[0]-pts[1]))]
                return e
            valid=False
            for start in starts:
                sol=least_squares(residual,start[:3*n],bounds=([-32,-32,35]*n,[32,32,110]*n),
                                  max_nfev=120,x_scale=[20,20,40]*n)
                pts=sol.x.reshape(n,3)
                if not sol.success or (n==2 and np.linalg.norm(pts[0]-pts[1])<23.999):
                    continue
                valid=True
                rss=np.sum(sol.fun[:48]**2)
                score=rss+3*n*np.log(48)
                if score<best[0]:
                    best=(score,keys,pts.tolist())
            if not valid:unavailable.append(keys)
    return (*best,unavailable)


def case(args):
    path,fold,n,rep=args
    with zipfile.ZipFile(path) as z:
        spec=json.loads(z.read('physics.json'))
        c=np.asarray(spec['centers'])
        medium,fine=[fields(z,c,l) for l in (1,2)]
    held=FOLDS[fold]
    _,lib=train_pair(medium,c,held)
    labels=list(lib)
    truth=[(labels[rep],held[rep%2 if n==1 else 0]),
           (labels[(3*rep+fold+1)%8],held[1])][:n]
    signal=sum(fine[k][i] for k,i in truth)
    rng=np.random.default_rng(12000+100*fold+10*n+rep)
    noise=rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
    starts=rng.uniform([-22,-22,44]*2,[22,22,94]*2,size=(3,6))
    starts=np.vstack([starts,np.roll(starts,3,axis=1)])
    rows=[]
    for sd in (1e-7,1e-6):
        score,keys,pts,unavailable=solve(signal+sd*noise,sd,lib,starts)
        exact=len(keys)==n and any(all(keys[j]==k and np.linalg.norm(c[i]-pts[j])<=1
              for (k,i),j in zip(truth,order)) for order in permutations(range(n)))
        rows.append(dict(fold=fold,rep=rep,n=n,sd=sd,pred=len(keys),exact=int(exact),
                         missing=len(unavailable),true_missing=int(any(sorted(a)==sorted(k for k,i in truth) for a in unavailable)),score=score,truth=truth,keys=keys,pts=pts))
    return rows


def main(path,workers,quick):
    import hashlib
    import scipy
    out=Path('results')/('014-quick' if quick else '014-full')
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        spec=json.loads(z.read('physics.json'))
        from catalog import PTS
        if spec['quick'] or not np.allclose(spec['points'],PTS) or not np.allclose(
                spec['centers'],[[0,0,62],[12,-9,48],[-14,8,76],[9,15,88]]):
            raise ValueError('Expected full 010 geometry')
    meta=out/'metadata.json'
    cfg=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version,
             digest=hashlib.sha256(path.read_bytes()+b''.join(Path(__file__).with_name(f).read_bytes()
                     for f in ('multipole.py','paircheck.py','blind.py','catalog.py','models.py'))).hexdigest())
    if meta.exists() and json.loads(meta.read_text())!=cfg:
        raise RuntimeError('Move old output directory before changing inputs')
    meta.write_text(json.dumps(cfg))
    tasks=[(path,f,n,r) for f in range(1 if quick else 4) for n in range(3)
           for r in range(1 if quick else 8)]
    def dest(t):
        return out/('%s-%s-%s.json'%t[1:])
    todo=[t for t in tasks if not dest(t).exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,(t,result) in enumerate(zip(todo,pool.map(case,todo)),1):
            tmp=dest(t).with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(dest(t))
            print(j,'/',len(todo),'new batches',flush=True)
    rows=[r for t in tasks for r in json.loads(dest(t).read_text())]
    with (out/'fits.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with zipfile.ZipFile(out/'014.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (meta,out/'fits.csv'):
            z.write(p,p.name)
    print(out/'014.zip')


if __name__=='__main__':
    if len(sys.argv) not in (3,4) or sys.argv[3:] not in ([],['quick']):
        sys.exit('Usage: multipole.py 010.zip workers [quick]')
    main(Path(sys.argv[1]),int(sys.argv[2]),len(sys.argv)==4)
