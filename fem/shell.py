"""003: axisymmetric conducting shell benchmark, SI, exp(+i omega t)."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import spherical_in, spherical_kn
from drift import W, measure

MU0=4e-7*np.pi
A,INNER,B,D=.005,.010,.012,.032
SIG={'C110':58e6,'6061':W,'empty':0.}
GAPS=(.005,.05,.25,.5,1.)
TONES=(500,5000)


def slope(fn,l,z):
    return z*fn(l,z,derivative=True)/fn(l,z)


@lru_cache(None)
def reflection(f,sample,wall,n):
    """Ratio of scattered to incident A_phi mode at outer radius B."""
    l=np.arange(1,n+1)
    k2=2j*np.pi*f*MU0
    y=slope(spherical_in,l,A*np.sqrt(k2*SIG[sample])) if SIG[sample] else l
    q=(l-y)/(l+1+y)
    if not wall:
        return q*(A/B)**(2*l+1)
    q=q*(A/INNER)**(2*l+1)
    y=(l-(l+1)*q)/(1+q)
    z=INNER*np.sqrt(k2*wall)
    t=B*np.sqrt(k2*wall)
    i,k=spherical_in,spherical_kn
    # Match A and its logarithmic derivative at inner shell face,
    # propagate decaying/growing ratio, then match to air outside.
    ratio=(slope(i,l,z)-y)/(y-slope(k,l,z))
    ratio*=k(l,t)/k(l,z)*i(l,z)/i(l,t)
    y=(slope(i,l,t)+ratio*slope(k,l,t))/(1+ratio)
    return (l-y)/(l+1+y)


def field(f,sample,wall,gap,move=False,n=48):
    """Secondary Bz only. Fixed source moment, scale Bz at origin for d=D."""
    r=B+gap
    d=r if move else D
    l=np.arange(1,n+1)
    weights=.5*l*(l+1)*(D/d)**3*(B/r)**3*(B*B/(r*d))**(l-1)
    return complex(weights@reflection(f,sample,wall,n))


def run(n=48):
    for move in (False,True):
        for g in GAPS:
            data={(f,w,s,g):field(f,s,w,g,move,n) for f in TONES
                  for w in (0,W,.95*W,1.05*W,.975*W,1.025*W) for s in SIG}
            for hz in [(500,),(5000,),TONES]:
                m=measure(data,g,hz,test=.025)
                bare=np.sqrt(np.mean([abs(data[f,0,'C110',g]-data[f,0,'6061',g])**2 for f in hz]))
                yield dict(moving_source=move,**m,bare=bare,shell_over_bare=m['contrast']/bare)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/shell.csv'))
    path=parser.parse_args().out
    path.parent.mkdir(exist_ok=True,parents=True)
    rows=list(run())
    with path.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path)
