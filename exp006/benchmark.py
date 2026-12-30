"""Experiment 006. Run from repository root. CPU only."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import csv
import hashlib
import itertools
import json
import platform
import zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import scipy
from scipy.optimize import least_squares
from shellcheck import coating_scan
from models import (np,receivers,sphere,real,random_ranks,scenarios,motion,MAT,TONES,MANY)


def save(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def deterministic(out,small):
    save(out/'coated.csv',list(coating_scan()))
    save(out/'random.csv',list(random_ranks(606,12 if small else 200)))
    ranks=[]
    for kind,n,f in itertools.product(('line','mixed'),(1,2,3,4,5,6,8,12,16),((500,),TONES,MANY)):
        for name,stats in scenarios(receivers(n,kind),f):
            if name.startswith('C') and len(f)!=1:continue
            ranks.append(dict(case=name,layout=kind,points=n,tones=len(f),**stats))
    save(out/'rank.csv',ranks)
    timing=[]
    for length,v,rate,mode in itertools.product((.75,1.99),(10,40,80),(1000,10000,50000),('wave','average')):
        timing.append(dict(length_m=length,mph=v,rate=rate,mode=mode,
                           carrier_at_or_above_nyquist=rate<=2*max(TONES),
                           **motion(length,v,rate,mode)))
    save(out/'time.csv',timing)
    # Compare physically distinct configurations without fitting.
    records=[]
    for kind,n in itertools.product(('line','mixed'),(1,2,4,8,16)):
        pts=receivers(n,kind)
        def z(x,y,h=62,r=5,s=25):
            return sphere([x,y,h],r,s,pts,MANY)
        k=np.sqrt(25/58)
        # Two reflected equal spheres versus one larger sphere. Same
        # frequency response per unit volume and same total volume.
        k2=2**(1/3)
        for pair,a,b in [('count',z(8,16,62,5,50)+z(8,-16,62,5,50),
                          z(8,16,62,5*k2,50/k2**2)),
                         ('mirror',z(8,14),z(8,-14)),
                         ('scale',z(0,0),z(0,0,62*k,5*k,58)),
                         ('unknown_gain',z(8,14),z(8,14,62,5*k,58)/k**3)]:
            records.append(dict(pair=pair,layout=kind,n=n,
                                relative_difference=np.linalg.norm(a-b)/np.linalg.norm(a)))
    save(out/'collisions.csv',records)


def fit(y,pts,f,metal,starts,offset):
    # Distance-normalized residuals for numerical stability only.
    def objective(p):
        e=sphere(p[:3],p[3],metal,pts,f)/np.sqrt(len(f))-y
        if offset:e=e-e.mean(axis=0)
        return real(e)/1e-5
    fits=[least_squares(objective,p,bounds=([-32,-32,35,2],[32,32,110,9]),
                        x_scale=[20,20,40,3],max_nfev=120) for p in starts]
    return min(fits,key=lambda x:x.cost)


def experiment(seed,small):
    rng=np.random.default_rng(seed)
    p=np.r_[rng.uniform(-18,18,2),rng.uniform(45,90),rng.uniform(3.5,6.5)]
    truth=MAT[seed%2]
    starts=[[0.,0.,65.,5.]]+[rng.uniform([-20,-20,42,3],[20,20,95,7])
                               for _ in range(1 if small else 3)]
    noise=rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
    rows=[]
    for n,f in itertools.product((4,8) if small else (3,4,6,8,12),((500,),TONES)):
        pts=receivers(n)
        ref=sphere(p[:3],p[3],truth,pts,f)/np.sqrt(len(f))
        for mode in ('clean','offset','gain_bias') if small else ('clean','offset','gain_bias','gradient'):
            # Offset fitted exactly as nuisance. Gain and gradient deliberately unmodeled.
            y=ref.copy()
            if mode=='offset':y+=1e-4*(1-.5j)
            if mode=='gain_bias':y*=1.10
            if mode=='gradient':y+=1e-5*pts[:,0,None]/40*(1+.2j)
            for sigma in ((0.,1e-7) if small else (0.,1e-9,1e-7,1e-6)):
                obs=y+noise[:n,:len(f)]*sigma
                fits=[fit(obs,pts,f,s,starts,mode=='offset') for s in MAT]
                best=min(fits,key=lambda a:a.cost)
                costs=np.sqrt([2*a.cost for a in fits])*1e-5
                tie=abs(costs[0]-costs[1])<1e-12
                win=int(np.argmin(costs))
                rows.append(dict(seed=seed,points=n,tones=len(f),mode=mode,noise=sigma,
                                 truth=truth,chosen='tie' if tie else MAT[win],
                                 correct=int(not tie and MAT[win]==truth),
                                 xyz_error_mm=float(np.linalg.norm(best.x[:3]-p[:3])),
                                 radius_error_mm=abs(best.x[3]-p[3]),
                                 residual_Al=costs[0],residual_Cu=costs[1],
                                 failed=int(not all(a.success for a in fits))))
    return rows


def job(arg):
    out,seed,small=arg
    path=out/f'seed-{seed}.json'
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(experiment(seed,small),allow_nan=False))
        tmp.replace(path)
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['quick','full'])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seeds',type=int)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    small=a.mode=='quick'
    n=a.seeds if a.seeds is not None else (2 if small else 40)
    if n<2 or n%2 or a.workers<1:p.error('Use a positive even seed count and positive worker count')
    out=a.out or Path('results')/('006-'+a.mode)
    out.mkdir(parents=True,exist_ok=True)
    m=out/'manifest.json'
    spec=dict(mode=a.mode,seeds=n,python=platform.python_version(),scipy=scipy.__version__,
              numpy=np.__version__,sha256=hashlib.sha256(Path(__file__).read_bytes()+
              Path(__file__).with_name('models.py').read_bytes()+Path(__file__).with_name('shellcheck.py').read_bytes()).hexdigest())
    if m.exists() and json.loads(m.read_text())!=spec:p.error('Different configuration: use --out')
    m.write_text(json.dumps(spec,indent=2))
    deterministic(out,small)
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,block in enumerate(pool.map(job,[(out,j,small) for j in range(n)]),1):
            rows.extend(block)
            print(i,'/',n,'seeds including resumed',flush=True)
    save(out/'fits.csv',rows)
    keys=('points','tones','mode','noise')
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    summary=[]
    for k,rs in sorted(groups.items()):
        summary.append(dict(zip(keys,k),n=len(rs),correct=sum(r['correct'] for r in rs),
                       ties=sum(r['chosen']=='tie' for r in rs),failed=sum(r['failed'] for r in rs),
                       median_mm=np.median([r['xyz_error_mm'] for r in rs if r['chosen']!='tie'])
                       if any(r['chosen']!='tie' for r in rs) else ''))
    save(out/'summary.csv',summary)
    with zipfile.ZipFile(out/'006.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['manifest.json','rank.csv','random.csv','coated.csv','collisions.csv','time.csv','fits.csv','summary.csv']:
            z.write(out/name,name)
    print(out/'006.zip')


if __name__=='__main__':
    main()
