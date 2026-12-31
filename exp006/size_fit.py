"""018. Blind count, metal, center and unknown radius in the opposed layout."""
from layout_fit import (np, layout, scenes, R, CONFIG, TONES, kernel, real, sphere,
                        response, least_squares, permutations, sys, Path, csv, json,
                        hashlib, zipfile, scipy, ProcessPoolExecutor)


def jac_object(q,m,pts):
    v=pts-q[:3]
    r=q[3]
    h=(v*v).sum(axis=1,keepdims=True)
    z=v[:,2:3]
    g=1.5*((5*z*z/h-1)*v-2*z*np.array([0,0,1]))/h**2.5
    amp=response(r,m,TONES)
    dr=(response(r+1e-4,m,TONES)-response(r-1e-4,m,TONES))/2e-4
    a=(g[:,None,:]*amp[None,:,None]).reshape(-1,3)
    b=kernel(q[:3],pts)[:,2,None]*dr
    j=np.column_stack([a,b.ravel()])/np.sqrt(2)
    return np.vstack([j.real,j.imag])


def fit(y,pts,sd,starts):
    scores=[float(np.sum(abs(y/sd)**2))]
    positions=[[]]
    for metals in CONFIG[1:]:
        n=len(metals)
        def residual(x):
            obs=sum(sphere(p[:3],p[3],m,pts) for p,m in zip(x.reshape(n,4),metals))
            return real(obs/np.sqrt(2)-y)/sd
        def jac(x):
            return np.hstack([jac_object(p,m,pts) for p,m in zip(x.reshape(n,4),metals)])/sd
        best=np.inf
        pos=[]
        for start in starts:
            s=least_squares(residual,start[:4*n],jac=jac,bounds=([-30]*3+[2.], [30]*3+[9.]) if n==1
                            else ([-30,-30,-30,2.]*2,[30,30,30,9.]*2),
                            x_scale=[20,20,20,3]*n,max_nfev=150)
            if not s.success:continue
            if n==2 and np.linalg.norm(s.x[:3]-s.x[4:7])<max(12,s.x[3]+s.x[7]):continue
            val=2*s.cost+4*n*np.log(48)
            if val<best:
                best=val
                pos=s.x.reshape(n,4).tolist()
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
    a=rng.uniform(-22,22,(4,6)).reshape(4,2,3)
    sizes=np.random.default_rng(18000+i)
    a=np.concatenate([a,sizes.uniform(3,7,(4,2,1))],axis=2).reshape(4,8)
    starts=np.vstack([a,np.roll(a,4,axis=1)])
    rows=[]
    cases={'replay':np.full(len(metals),R)}
    if metals:cases['varied']=sizes.uniform(3,8,len(metals))
    for mode,radii in cases.items():
        for d in [70,140,280]:
            pts=layout('opposed',d)
            sig=sum(sphere(p,r,m,pts) for p,r,m in zip(x,radii,metals))/np.sqrt(2)
            for sd in [1e-7,1e-6]:
                pred,pos,scores=fit(sig+sd*noise,pts,sd,starts)
                err=rad=None
                if pred==metals:
                    err,rad=min((max([float(np.linalg.norm(x[j]-pos[k][:3])) for j,k in enumerate(o)]+[0.]),
                                 max([abs(float(radii[j])-pos[k][3]) for j,k in enumerate(o)]+[0.]))
                                for o in permutations(range(len(pred))) if tuple(pred[k] for k in o)==metals)
                rows.append(dict(scene=i,mode=mode,radius=d,sd=sd,n=len(metals),truth=metals,
                                 centers=x.tolist(),radii=radii.tolist(),count=len(pred),pred=pred,xyzr=pos,
                                 error_mm=err,radius_error_mm=rad,exact=int(err is not None and err<=1),
                                 missing=scores.count(None),true_missing=int(scores[i%6] is None),scores=scores))
    return rows


def main(workers,quick):
    out=Path('results')/('018-quick' if quick else '018-full')
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
             sha256=hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes()
                 for f in ('size_fit.py','layout_fit.py','layout.py','models.py'))).hexdigest())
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
    with zipfile.ZipFile(out/'018.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (meta,out/'fits.csv'):z.write(p,p.name)
    print(out/'018.zip')


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ['quick','full']:
        sys.exit('Usage: size_fit.py quick|full workers')
    main(int(sys.argv[2]),sys.argv[1]=='quick')
