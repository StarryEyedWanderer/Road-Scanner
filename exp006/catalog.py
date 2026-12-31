"""011. One known object. Hold one position out of a small response catalog."""
import csv
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from scipy.optimize import least_squares
from models import kernel, real, receivers, sphere

PTS=receivers(12)
R=(384*3/(4*np.pi))**(1/3)


def fields(z,centers,level):
    data={}
    for metal,s in [('6061',25.),('C110',58.)]:
        data['sphere',metal]=np.stack([sphere(c,R,s,PTS) for c in centers])/np.sqrt(2)
        for name in ['block','L_flat','L_edge']:
            def read(f):
                a=np.array(json.loads(z.read(f'{name}-{metal}-{f}-{level}.json'))['field'])
                return (a[:,0]+1j*a[:,1]).reshape(4,12)
            data[name,metal]=np.stack([read(500),read(5000)],axis=-1)/np.sqrt(2)
    return data


def axis(x):
    return kernel(x,PTS)[:,2,None]


def estimate(x,y):
    k=axis(x)
    return (k.T@y)/(k.T@k)


def train(data,centers,held):
    return {label:np.mean([estimate(c,obs[i]) for i,c in enumerate(centers)
                           if i!=held],axis=0) for label,obs in data.items()}


def fit(y,sd,start,signature=None):
    def residual(x):
        a=estimate(x,y) if signature is None else signature
        return real(axis(x)*a-y)/sd
    sol=least_squares(residual,start,bounds=([-32,-32,35],[32,32,110]))
    if not sol.success:
        raise RuntimeError(sol.message)
    return 2*sol.cost,sol.x


def run(path):
    with zipfile.ZipFile(path) as z:
        spec=json.loads(z.read('physics.json'))
        centers=np.asarray(spec['centers'])
        if spec['quick'] or centers.shape!=(4,3) or not np.allclose(spec['points'],PTS):
            raise ValueError('Expected full 010 geometry')
        medium,fine=[fields(z,centers,l) for l in (1,2)]
    for i,c in enumerate(centers):
        library=train(medium,centers,i)
        for rep in range(4):
            rng=np.random.default_rng(10100+10*i+rep)
            rng.uniform([-22,-22,44,3]*2,[22,22,94,7]*2,size=(5,8))
            noise=rng.normal(size=(12,2))+1j*rng.normal(size=(12,2))
            for label,signal in fine.items():
                for sd in [1e-7,1e-6]:
                    y=signal[i]+noise*sd
                    free,x=min((fit(y,sd,start) for start in ([0,0,60],[0,0,90])),
                               key=lambda t:t[0])
                    scores=sorted((fit(y,sd,x,a)[0],key) for key,a in library.items())
                    best,key=scores[0]
                    _,pos=fit(y,sd,x,library[key])
                    err=np.linalg.norm(pos-c)
                    yield dict(shape=label[0],metal=label[1],center=i,rep=rep,sd=sd,
                               predicted_shape=key[0],predicted_metal=key[1],
                               free_error_mm=np.linalg.norm(x-c),error_mm=err,
                               free_rss=free,rss=best,margin=scores[1][0]-best,
                               joint=int(label[1]==key[1] and err<=1),
                               exact=int(label==key and err<=1))


if __name__=='__main__':
    rows=list(run(sys.argv[1]))
    out=Path(sys.argv[2] if len(sys.argv)>2 else 'results/011.csv')
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name in ['sphere','block','L_flat','L_edge']:
        for sd in [1e-7,1e-6]:
            a=[r for r in rows if r['shape']==name and r['sd']==sd]
            print(name,sd,len(a),'metal',sum(r['metal']==r['predicted_metal'] for r in a),
                  'joint',sum(r['joint'] for r in a),'exact',sum(r['exact'] for r in a),
                  'free within 1 mm',sum(r['free_error_mm']<=1 for r in a),
                  'median RSS',round(np.median([r['rss'] for r in a]),1))
