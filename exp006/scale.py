"""020. Paired size sweep with unknown radii and fresh scene roots."""
from size_fit import (np, layout, scenes, CONFIG, sphere, fit, sys, Path, csv, json,
                      hashlib, zipfile, scipy, ProcessPoolExecutor)
from volume import volumes

SIZES=(3.,4.5,6.,8.)


def decision(scores,weight):
    n=np.array([0,1,1,2,2,2])
    values=np.array([np.inf if s is None else s for s in scores])
    return int(np.argmin(values+(weight-1)*4*n*np.log(48)))


def batch(i):
    # Each set of seven cases has one blank, three singles and three pairs.
    label=(0,1,2,1+i//7%2,3,4,5)[i%7]
    metals=CONFIG[label]
    rng=np.random.default_rng(200000+i)
    x=next(scenes(201000+i,1))[:len(metals)]
    if len(metals)==1:x=rng.uniform(-18,18,(1,3))
    noise=rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
    a=rng.uniform([-22,-22,-22,3]*2,[22,22,22,7]*2,(4,8))
    starts=np.vstack([a,np.roll(a,4,axis=1)])
    rows=[]
    for d in [140,280]:
        pts=layout('opposed',d)
        for r in SIZES if metals else (0.,):
            sig=sum(sphere(p,r,m,pts) for p,m in zip(x,metals))/np.sqrt(2)
            for sd in [1e-7,1e-6]:
                pred,pos,scores=fit(sig+sd*noise,pts,sd,starts)
                assert CONFIG[decision(scores,1)]==pred
                v=volumes(metals,[r]*len(metals))
                w=volumes(pred,[q[3] for q in pos])
                rows.append(dict(scene=i,array_mm=d,object_diameter_mm=2*r,sd=sd,
                    n=len(metals),truth=metals,centers=x.tolist(),pred=pred,xyzr=pos,
                    count=len(pred),half_count=len(CONFIG[decision(scores,.5)]),
                    raw_count=len(CONFIG[decision(scores,0)]),
                    bulk=float(abs(v.sum()-w.sum())/v.sum()) if metals else None,
                    by_metal=float(abs(v-w).sum()/v.sum()) if metals else None,
                    missing=scores.count(None),true_missing=int(scores[label] is None),scores=scores))
    return rows


def main(workers,quick):
    out=Path('results')/('020-quick' if quick else '020-full')
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
             sha256=hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes()
                 for f in ('scale.py','volume.py','size_fit.py','layout_fit.py','layout.py','models.py'))).hexdigest())
    meta=out/'metadata.json'
    if meta.exists() and json.loads(meta.read_text())!=cfg:raise RuntimeError('Move prior results first')
    meta.write_text(json.dumps(cfg))
    ids=range(7 if quick else 112)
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
    with zipfile.ZipFile(out/'020.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (meta,out/'fits.csv'):z.write(p,p.name)
    print(out/'020.zip')


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ['quick','full']:
        sys.exit('Usage: scale.py quick|full workers')
    main(int(sys.argv[2]),sys.argv[1]=='quick')
