"""One isolated, centered sphere in an unknown concentric conductive shell.
Only the uniform-drive l=1 term survives. All lengths in mm.
"""
import numpy as np
from scipy.special import spherical_in, spherical_kn
from models import rank_stats, jacobian, response, MANY, TONES


def coated(p,freq):
    # Solid core, air cavity, then a nonmagnetic conducting shell.
    r,sig,inner,h,wall=p
    k2=2j*np.pi*np.asarray(freq)*4e-7*np.pi
    outer=inner+h
    q=response(r,sig,freq)/inner**3
    y=(1-2*q)/(1+q)
    z,t=np.sqrt(k2*wall)*inner,np.sqrt(k2*wall)*outer
    i,k=spherical_in,spherical_kn
    def slope(fn,x):
        return x*fn(1,x,derivative=True)/fn(1,x)
    ratio=(slope(i,z)-y)/(y-slope(k,z))
    ratio*=k(1,t)/k(1,z)*i(1,z)/i(1,t)
    y=(slope(i,t)+ratio*slope(k,t))/(1+ratio)
    return outer**3*(1-y)/(2+y)


def coating_scan():
    p=np.array([5.,35.,10.,2.,25.])
    for hz in [(500,),TONES,(250,500,2000,5000),MANY]:
        for n in (1,4,8):
            d=np.linspace(30,90,n)
            for unknown in (2,3,4,5):
                indices=[0,1,4,3,2][:unknown]
                def obs(v):
                    params=p.copy()
                    params[indices]=v
                    return coated(params,hz)/d[:,None]**3
                stats=rank_stats(jacobian(obs,p[indices],[1.,10.,10.,.5,1.][:unknown]))
                yield dict(tones=len(hz),points=n,**stats)
