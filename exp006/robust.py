"""009. Paired count tests with curved backgrounds and interaction mismatch."""
import argparse
import hashlib
import json
import platform
import zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from count import (np,scipy,save,scene,receivers,predict,evaluate,candidates,CONFIGS,
                   projector,TONES)
from scipy.stats import chi2
from models import response,kernel


def coupled(pts,objects):
    """Mutual point dipoles. Leading-order approximation, no higher multipoles."""
    if len(objects)!=2:
        return predict(pts,objects)
    x,y=objects
    delta=np.subtract(x[:3],y[:3])
    d=np.linalg.norm(delta)
    unit=delta/d
    T=(3*np.outer(unit,unit)-np.eye(3))/(2*d**3)
    a,b=(response(obj[3],obj[4],TONES) for obj in objects)
    drive=np.array([0.,0.,1.])/np.sqrt(2)
    I=np.eye(3)
    fields=[]
    for u,v in zip(a,b):
        mat=np.block([[I,-u*T],[-v*T,I]])
        m=np.linalg.solve(mat,np.r_[u*drive,v*drive])
        fields.append(kernel(x[:3],pts)@m[:3]+kernel(y[:3],pts)@m[3:])
    return np.array(fields).T


def quadratic(pts):
    x,y=pts[:,:2].T/40
    X=np.column_stack([np.ones(len(x)),x,y,x*x,x*y,y*y])
    return np.eye(len(x))-X@np.linalg.pinv(X)


def empty_threshold(P):
    # Real and imaginary components of two tones, after orthogonal projection.
    return float(chi2.isf(.01,4*np.linalg.matrix_rank(P)))


def case(seed,small=False):
    truth=scene(seed)
    pts=receivers(12)
    rng=np.random.default_rng(9000+seed)
    def noise():
        return rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
    e,ref=noise(),noise()
    x,y=pts[:,0,None]/40,pts[:,1,None]/40
    phi=rng.uniform(0,2*np.pi)
    bg=1e-5*(1+.2j)*(.35+x*np.cos(phi)+y*np.sin(phi)+.5*(x*x-y*y))
    starts=[rng.uniform([-22,-22,44,3]*2,[22,22,94,7]*2) for _ in range(5)]
    swapped=[np.roll(s,4) for s in starts]
    free=predict(pts,truth)
    interact=coupled(pts,truth)
    mismatch=np.linalg.norm(interact-free)/max(np.linalg.norm(free),1e-30)
    rows=[]
    for sigma in ([1e-6] if small else [1e-7,1e-6]):
        methods=[
            ('stable',free+sigma*(e-ref),np.eye(12),np.sqrt(2)),
            ('interaction',interact+sigma*(e-ref),np.eye(12),np.sqrt(2)),
            ('plane',free+bg+sigma*e,projector(pts,'plane'),1),
            ('quadratic',free+bg+sigma*e,quadratic(pts),1),
            ('cubic_leak',free+bg+sigma*e+2e-6*(x*np.cos(phi)+y*np.sin(phi))**3,quadratic(pts),1)]
        for name,obs,P,scale in methods:
            if name=='interaction' and len(truth)!=2:continue
            # Original and swapped starts use identical measurements. No truth labels in fits.
            first=list(candidates(obs,pts,P,sigma*scale,starts))
            second=list(candidates(obs,pts,P,sigma*scale,swapped))
            paired=[min(a,b,key=lambda v:v[0]) for a,b in zip(first,second)]
            for version,fits in [('original',first),('paired',paired)]:
                score,pred,_=min(fits,key=lambda v:v[0])
                err,correct=evaluate(truth,pred)
                missing=[str(cfg) for cfg,fit in zip(CONFIGS,fits) if not np.isfinite(fit[0])]
                threshold=empty_threshold(P)
                keep_empty=fits[0][0]<=threshold
                gated=0 if keep_empty else len(pred)
                rows.append(dict(empty_score=fits[0][0],empty_threshold=threshold,
                    gated_count=gated,gated_count_ok=int(gated==len(truth)),
                    gated_joint=int(not truth if keep_empty else correct and (err is None or err<=1)),
                    seed=seed,split='repeat' if seed<120 else 'new',
                    method=name,version=version,sigma=sigma,actual=len(truth),estimated=len(pred),
                    truth=truth,prediction=pred,score=score,missing=missing,
                    complete=int(not missing),count_ok=int(len(truth)==len(pred)),
                    joint=int(correct and (err is None or err<=1)),metals_ok=int(correct),
                    max_error_mm=err,relative_coupling=float(mismatch)))
    return rows


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in ('split','method','version','sigma','actual'))].append(r)
    for (split,method,version,sigma,n),rs in sorted(groups.items()):
        errors=[r['max_error_mm'] for r in rs if r['max_error_mm'] is not None]
        yield dict(split=split,method=method,version=version,noise=sigma,actual=n,total=len(rs),
            **{f'pred_{k}':sum(r['estimated']==k for r in rs) for k in range(3)},
            **{k:sum(r[k] for r in rs) for k in ('complete','count_ok','metals_ok','joint','gated_count_ok','gated_joint')},
            complete_joint=sum(r['joint']*r['complete'] for r in rs),
            median_worst_mm=np.median(errors) if errors else '')


def job(args):
    folder,seed,small=args
    path=folder/f'{seed}.json'
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(case(seed,small),allow_nan=False))
        tmp.replace(path)
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['quick','full'])
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    small=args.mode=='quick'
    out=args.out or Path('results')/('009-'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    spec=dict(mode=args.mode,python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,sha256=hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes()
        for n in ('models.py','benchmark.py','background.py','count.py','robust.py'))).hexdigest())
    if manifest.exists() and json.loads(manifest.read_text())!=spec:
        parser.error('Configuration changed. Use another --out directory.')
    manifest.write_text(json.dumps(spec,indent=2))
    seeds=[0,1,89] if small else range(240)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(job,[(out,s,small) for s in seeds]),1):
            rows.extend(result)
            print(f'{i}/{len(seeds)} including resumed',flush=True)
    save(out/'fits.csv',rows)
    save(out/'summary.csv',list(summarize(rows)))
    with zipfile.ZipFile(out/'009.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('manifest.json','summary.csv','fits.csv'):
            z.write(out/name,name)
    print(out/'009.zip')


if __name__=='__main__':
    main()
