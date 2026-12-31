"""024. Matched single/pair decisions with new receiver channels or lower noise."""
from twins import (np, layout, scenes, CONFIG, real, least_squares, volumes, sys, Path,
                   csv, json, hashlib, zipfile, scipy, ProcessPoolExecutor)
from vector import field, grad, MODES


def solve(y,pts,sd,starts,mode):
    scores=[float(np.sum(abs(y/sd)**2))]
    positions=[[]]
    for metals in CONFIG[1:]:
        n=len(metals)
        def residual(x):
            obs=sum(field(p,m,pts,mode) for p,m in zip(x.reshape(n,4),metals))
            return real(obs-y)/sd
        def jac(x):
            return np.hstack([grad(p,m,pts,mode) for p,m in zip(x.reshape(n,4),metals)])/sd
        best=np.inf
        pos=[]
        for start in starts:
            s=least_squares(residual,start[:4*n],jac=jac,
                            bounds=([-30,-30,-30,2.]*n,[30,30,30,14.]*n),
                            x_scale=[20,20,20,3]*n,max_nfev=150)
            if not s.success:continue
            if n==2 and np.linalg.norm(s.x[:3]-s.x[4:7])<max(12,s.x[3]+s.x[7]):continue
            val=2*s.cost+4*n*np.log(48)
            if val<best:
                best=val
                pos=s.x.reshape(n,4).tolist()
        scores.append(float(best) if np.isfinite(best) else None)
        positions.append(pos)
    def choose(factor):
        return min((i for i,v in enumerate(scores) if v is not None),
                   key=lambda i:scores[i]+4*len(CONFIG[i])*np.log(factor))
    j=choose(1)
    return CONFIG[j],positions[j],scores,CONFIG[choose(y.size*2/48)]


def batch(i):
    rng=np.random.default_rng(240000+i)
    pair=CONFIG[3+i%3]
    single=(pair[(i//3)%2],)
    x=next(scenes(241000+i,1))
    pts=layout('opposed',280)
    noise=rng.normal(size=(12,3,2))+1j*rng.normal(size=(12,3,2))
    a=rng.uniform([-22,-22,-22,3]*2,[22,22,22,12]*2,(4,8))
    starts=np.vstack([a,np.roll(a,4,axis=1)])
    rows=[]
    for r in [6.,8.]:
        for metals,centers,radius in [(single,x.mean(axis=0,keepdims=True),r*2**(1/3)),(pair,x,r)]:
            for label in (*MODES,'quiet'):
                mode='axial' if label=='quiet' else label
                e=noise[:,2:,:] if mode=='axial' else noise
                sig=sum(field(np.r_[p,radius],m,pts,mode) for p,m in zip(centers,metals))
                for sd in (3e-7,1e-6):
                    sigma=sd/np.sqrt(3) if label=='quiet' else sd
                    pred,pos,scores,bic=solve(sig+sigma*e,pts,sigma,starts,mode)
                    v=volumes(metals,[radius]*len(metals))
                    w=volumes(pred,[q[3] for q in pos])
                    rows.append(dict(scene=i,pair_diameter=2*r,diameter=2*radius,
                        mode=label,sd=sd,n=len(metals),truth=metals,centers=centers.tolist(),
                        pred=pred,bic_pred=bic,xyzr=pos,count=len(pred),correct=int(metals==pred),
                        bulk=float(abs(v.sum()-w.sum())/v.sum()),by_metal=float(abs(v-w).sum()/v.sum()),
                        missing=scores.count(None),true_missing=int(scores[CONFIG.index(metals)] is None),
                        scores=scores))
    return rows


def main(workers,quick):
    out=Path('results')/('024-quick' if quick else '024-full')
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
             sha256=hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes()
                 for f in ('readout.py','vector.py','twins.py','volume.py','size_fit.py','layout_fit.py','layout.py','models.py'))).hexdigest())
    meta=out/'metadata.json'
    if meta.exists() and json.loads(meta.read_text())!=cfg:raise RuntimeError('Move prior results first')
    meta.write_text(json.dumps(cfg))
    ids=range(3 if quick else 48)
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
    with zipfile.ZipFile(out/'024.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (meta,out/'fits.csv'):z.write(p,p.name)
    print(out/'024.zip')


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ['quick','full']:
        sys.exit('Usage: readout.py quick|full workers')
    main(int(sys.argv[2]),sys.argv[1]=='quick')
