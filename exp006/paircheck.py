"""013. Diagnose 012 pair localization with labels and initial centers supplied."""
import ast
from catalog import (csv, json, zipfile, sys, Path, fields, np, axis, estimate,
                     least_squares, real, PTS, kernel)
from blind import FOLDS


def basis(x):
    # Dipoles plus five independent symmetric traceless first derivatives.
    k=kernel(x,PTS)
    d=PTS-x
    r2=(d*d).sum(axis=1)
    dx,dy,z=d.T
    scale=1.5/r2**2.5
    a=5*z/r2
    return np.column_stack([k,scale*(z-a*dx*dx),scale*(z-a*dy*dy),
                            -scale*a*dx*dy,scale*dx*(1-a*z),scale*dy*(1-a*z)])


def train_pair(medium,c,held):
    idx=[i for i in range(4) if i not in held]
    b=np.vstack([basis(c[i]) for i in idx])
    dip={k:np.mean([estimate(c[i],v[i]) for i in idx],axis=0) for k,v in medium.items()}
    quad={k:np.linalg.lstsq(b,np.vstack([v[i] for i in idx]),rcond=None)[0]
          for k,v in medium.items()}
    return dip,quad


def check(y,sd,kernels,amps,pos):
    def predict(x):
        return sum(kernels(p)@a for p,a in zip(x.reshape(2,3),amps))
    def cost(x):
        return np.r_[real(predict(x)-y)/sd,100*max(0,24-np.linalg.norm(x[:3]-x[3:]))]
    sol=least_squares(cost,pos.ravel(),bounds=([-32,-32,35]*2,[32,32,110]*2),x_scale=[20,20,40]*2)
    if not sol.success or np.linalg.norm(sol.x[:3]-sol.x[3:])<23.999:
        return None,None
    return np.max(np.linalg.norm(sol.x.reshape(2,3)-pos,axis=1)),sum(sol.fun[:48]**2)+6*np.log(48)


def run(source,archive):
    with zipfile.ZipFile(source) as z:
        c=np.array(json.loads(z.read('physics.json'))['centers'],float)
        medium,fine=[fields(z,c,l) for l in (1,2)]
    with zipfile.ZipFile(archive) as z:
        rows=list(csv.DictReader(z.read('fits.csv').decode().splitlines()))
    for r in rows:
        if r['n']!='2':continue
        f,j,sd=int(r['fold']),int(r['rep']),float(r['sd'])
        held=FOLDS[f]
        dip,quad=train_pair(medium,c,held)
        truth=ast.literal_eval(r['truth'])
        assert [i for _,i in truth]==list(held)
        labels=[tuple(k) for k,i in truth]
        pos=c[list(held)]
        scene=sum(fine[k][i] for k,i in zip(labels,held))
        rng=np.random.default_rng(12000+100*f+20+j)
        noise=sd*(rng.normal(size=(12,2))+1j*rng.normal(size=(12,2)))
        matched=sum(axis(p)*dip[k] for p,k in zip(pos,labels))
        result=dict(fold=f,rep=j,noise=sd,blind=int(r['exact']))
        for mode,sig,func,lib in [('dip',scene,axis,dip),('quad',scene,basis,quad),
                                  ('control',matched,axis,dip),('clean',scene,axis,dip)]:
            e,s=check(sig+(0 if mode=='clean' else noise),sd,func,[lib[k] for k in labels],pos)
            result[mode]=e
            if mode=='dip':result['improves']=int(s is not None and s<float(r['score'])-1e-3)
        yield result


if __name__=='__main__':
    rows=list(run(*sys.argv[1:]))
    assert len(rows)==64
    for sd in [1e-7,1e-6]:
        a=[r for r in rows if r['noise']==sd]
        print(sd,'better score',sum(r['improves'] for r in a))
        for key in ['dip','quad','control','clean']:
            v=[r[key] for r in a if r[key] is not None]
            print(key,len(v),sum(x<=1 for x in v),np.median(v))
    Path('results').mkdir(exist_ok=True)
    with open('results/013.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
