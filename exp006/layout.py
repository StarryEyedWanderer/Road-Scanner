"""015. Compare 12 axial receivers at equal radius in a uniform axial field."""
import csv
from pathlib import Path
import numpy as np
from models import sphere,jacobian

R=(384*3/(4*np.pi))**(1/3)


def layout(name,d):
    a=np.arange(12)*np.pi/3
    z=np.repeat([.94,.7],6)
    a[6:]+=np.pi/6
    if name=='opposed':
        z=np.repeat([.82,-.82],6)
    elif name=='surround':
        z=(np.arange(12)+.5)/6-1
        a=np.arange(12)*np.pi*(3-np.sqrt(5))
    elif name!='cap':
        raise ValueError(name)
    rho=np.sqrt(1-z*z)
    return d*np.column_stack([rho*np.cos(a),rho*np.sin(a),z])


def scenes(seed,n):
    rng=np.random.default_rng(seed)
    for _ in range(n):
        v=rng.normal(size=3)
        h=v/np.linalg.norm(v)*16
        mid=rng.uniform(-5,5,3)
        yield np.array([mid-h,mid+h])


def bound(pts,p,metals,sd=1e-7):
    def signal(x):
        return sum(sphere(c,R,m,pts) for c,m in zip(x.reshape(2,3),metals))/np.sqrt(2)
    j=jacobian(signal,p.ravel(),np.ones(6),step=1e-3)
    _,s,v=np.linalg.svd(j,full_matrices=False)
    if s[-1]<1e-12*s[0]:return np.inf
    var=((sd*v/s[:,None])**2).sum(axis=0)
    return np.sqrt(var.reshape(2,3).sum(axis=1).max())


if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    with open('results/015.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['radius_mm','metals','layout','median_mm','p90_mm'])
        for d in (70,140,280,560,1000):
            for metals in [(25,25),(25,58)]:
                for name in ['cap','opposed','surround']:
                    pts=layout(name,d)
                    v=[bound(pts,p,metals) for p in scenes(1500,100)]
                    w.writerow([d,str(metals),name,*np.percentile(v,[50,90])])
                    print(d,metals,name,'%.4g %.4g'%tuple(np.percentile(v,[50,90])))
