"""019. Audit inventory and model choice in 018 using the saved predictions."""
import ast
import csv
import sys
import zipfile
from pathlib import Path
import numpy as np


def volumes(metals,radii):
    return np.array([sum(r**3 for m,r in zip(metals,radii) if m==k) for k in (25,58)])*(4*np.pi/3)


def audit(path):
    with zipfile.ZipFile(path) as z:
        rows=list(csv.DictReader(z.read('fits.csv').decode().splitlines()))
    for r in rows:
        if r['n']=='0':continue
        t,p,rad,xyzr,scores=[ast.literal_eval(r[k]) for k in ('truth','pred','radii','xyzr','scores')]
        v=volumes(t,rad)
        w=volumes(p,[q[3] for q in xyzr])
        rss=[s-4*n*np.log(48) if s is not None else np.inf
             for s,n in zip(scores,[0,1,1,2,2,2])]
        yield dict(scene=r['scene'],mode=r['mode'],radius=r['radius'],sd=r['sd'],
                   n=len(t),count=len(p),metals=int(t==p),bulk=abs(w.sum()-v.sum())/v.sum(),
                   by_metal=abs(w-v).sum()/v.sum(),pair_gain=min(rss[1:3])-min(rss[3:]))


if __name__=='__main__':
    rows=list(audit(sys.argv[1]))
    Path('results').mkdir(exist_ok=True)
    with open('results/019.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for mode in ['replay','varied']:
        for d in ('70','140','280'):
            for sd in ('1e-07','1e-06'):
                a=[r for r in rows if (r['mode'],r['radius'],r['sd'])==(mode,d,sd)]
                b=[r['pair_gain'] for r in a if r['n']==2]
                print(mode,d,sd,len(a),'count/metal/bulk10/by10',
                      sum(r['n']==r['count'] for r in a),sum(r['metals'] for r in a),
                      sum(r['bulk']<=.1 for r in a),sum(r['by_metal']<=.1 for r in a),
                      'pair gain >0 / median',sum(x>0 for x in b),round(np.median(b),2))
