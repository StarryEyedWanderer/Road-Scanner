"""007: paired background corrections for the stationary sphere benchmark."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import platform
import zipfile
from concurrent.futures import ProcessPoolExecutor
from benchmark import np, scipy, least_squares, save
from models import real, receivers, sphere, MAT, TONES


def projector(pts,method):
    x,y=pts[:,:2].T/40
    basis={'x':[x], 'plane':[np.ones(len(x)),x,y]}
    I=np.eye(len(x))
    if method in ('raw','blank'):
        return I
    B=np.column_stack(basis[method])
    return I-B@np.linalg.pinv(B)


def estimate(obs,pts,P,starts):
    def loss(p,metal):
        return real(P@(sphere(p[:3],p[3],metal,pts,TONES)/np.sqrt(2)-obs))/1e-5
    fits=[]
    for metal in MAT:
        runs=[least_squares(loss,start,args=(metal,),bounds=([-32,-32,35,2],[32,32,110,9]),
                            x_scale=[20,20,40,3],max_nfev=120) for start in starts]
        fits.append(min(runs,key=lambda a:a.cost))
    scores=np.sqrt([2*a.cost for a in fits])*1e-5
    i=int(np.argmin(scores))
    return (None if abs(scores[0]-scores[1])<1e-12 else MAT[i],
            fits[i].x, int(not all(a.success for a in fits)))


def run_seed(seed,quick):
    rng=np.random.default_rng(seed)
    # Same random draw order as 006 full, including the four starts.
    truth=MAT[seed%2]
    p=np.r_[rng.uniform(-18,18,2),rng.uniform(45,90),rng.uniform(3.5,6.5)]
    starts=[[0.,0.,65.,5.]]+[rng.uniform([-20,-20,42,3],[20,20,95,7]) for _ in range(3)]
    def noise():
        return rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
    e,blank_e=noise(),noise()
    phi=rng.uniform(0,2*np.pi)
    rows=[]
    for n in ([12] if quick else [8,12]):
        pts=receivers(n)
        x,y=pts[:,0,None]/40,pts[:,1,None]/40
        slope=x*np.cos(phi)+y*np.sin(phi)
        a=1e-5*(1+.2j)
        backgrounds={'clean':0*x,'old':a*x,'rotated':a*(slope+.35),
                     'curved':a*(slope+.35+.5*(x*x-y*y))}
        signal=sphere(p[:3],p[3],truth,pts,TONES)/np.sqrt(2)
        for name,bg in backgrounds.items():
            for sigma in ([1e-6] if quick else [1e-7,1e-6]):
                obs=signal+bg+sigma*e[:n]
                for method in ('raw','x','plane','blank'):
                    ref=bg+sigma*blank_e[:n] if method=='blank' else 0
                    chosen,q,failed=estimate(obs-ref,pts,projector(pts,method),starts)
                    err=float(np.linalg.norm(p[:3]-q[:3]))
                    rows.append(dict(seed=seed,split='repeat' if seed<40 else 'new',
                        points=n,background=name,sigma=sigma,method=method,
                        truth=truth,chosen=chosen,failed=failed,correct=int(chosen==truth),
                        position_mm=err,joint=int(chosen==truth and err<=1 and not failed)))
    return rows


def checkpoint(args):
    out,seed,quick=args
    file=out/f'{seed}.json'
    if not file.exists():
        tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(run_seed(seed,quick),allow_nan=False))
        tmp.replace(file)
    return json.loads(file.read_text())


def summarize(rows):
    fields=('split','points','background','sigma')
    groups=defaultdict(dict)
    for r in rows:
        groups[tuple(r[f] for f in fields)+(r['method'],)][r['seed']]=r
    for key,g in sorted(groups.items()):
        raw=groups[key[:-1]+('raw',)]
        diffs=[v['joint']-raw[s]['joint'] for s,v in g.items()]
        errs=[r['position_mm'] for r in g.values() if r['chosen'] is not None and not r['failed']]
        yield dict(zip(fields+('method',),key),n=len(g),
            **{k:sum(r[k] for r in g.values()) for k in ('correct','joint','failed')},
            ties=sum(r['chosen'] is None for r in g.values()),
            wins=diffs.count(1),losses=diffs.count(-1),
            median_mm=np.median(errs) if errs else '',p95_mm=np.percentile(errs,95) if errs else '')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['quick','full'])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    small=args.mode=='quick'
    out=args.out or Path('results')/('007-'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(mode=args.mode,python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,sha256=hashlib.sha256(b''.join(Path(__file__).with_name(name).read_bytes()
        for name in ('benchmark.py','models.py','background.py'))).hexdigest())
    path=out/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=spec:p.error('Use a new --out directory')
    path.write_text(json.dumps(spec,indent=2))
    rows=[]
    seeds=[0,1,40,41] if small else range(80)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,block in enumerate(pool.map(checkpoint,[(out,s,small) for s in seeds]),1):
            rows.extend(block)
            print(f'{i}/{len(seeds)} including resumed',flush=True)
    save(out/'fits.csv',rows)
    save(out/'summary.csv',list(summarize(rows)))
    with zipfile.ZipFile(out/'007.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('manifest.json','summary.csv','fits.csv'):z.write(out/name,name)
    print(out/'007.zip')


if __name__=='__main__':
    main()
