"""004. Separate geometry, white noise, shape ambiguity and skin effects."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import eval_gegenbauer, spherical_in, spherical_kn
from scipy.optimize import minimize_scalar
from shell import MU0, B, D, SIG, W, reflection, slope

DIST=(.05,.1,.25,.5,1.,2.)


def loop(d,r,l):
    # Average received Bz over a disk, relative to the value on its axis.
    # Reciprocity gives the identical multiplier for fixed transmitter moment.
    c=d/np.hypot(d,r)
    return c**(l+2)*2*eval_gegenbauer(l-1,1.5,c)/(l*(l+1))


def contrast(d,tx,rx,f=500,n=32):
    l=np.arange(1,n+1)
    delta=reflection(f,'C110',W,n)-reflection(f,'6061',W,n)
    weights=.5*l*(l+1)*(D/d)**3*(B/d)**(2*l+1)
    return (weights*loop(d,tx,l)*loop(d,rx,l))@delta


def geometry():
    for f in (500,5000):
        for radius in (0.,.05,.25,.5):
            for rx in sorted({0.,radius}):
                last=None
                for d in DIST:
                    signal=abs(contrast(d,radius,rx,f))
                    exponent='' if not last else np.log(last[1]/signal)/np.log(d/last[0])
                    yield dict(hz=f,tx_m=radius,rx_m=rx,d_m=d,contrast=signal,
                               exponent_since_previous=exponent,
                               ratio_to_point=signal/abs(contrast(d,0,0,f)))
                    last=d,signal


def sensor():
    for length in (.75,1.99):
        T=length/(80*.44704)
        for f in (500,5000):
            # Smaller eigenvalue of Gram matrix for cos, sin over T.
            loss=abs(np.sinc(2*f*T))
            for asd in (10,100,300,1000):
                rms=asd/np.sqrt(T*(1-loss))
                for pitch in (.01,.1,1.):
                    mod=80*.44704/pitch
                    yield dict(length_m=length,ms=T*1000,hz=f,cycles=f*T,
                               white_ft_sqrt_hz=asd,worst_quadrature_rms_ft=rms,
                               pitch_m=pitch,modulation_hz=mod,upper_sideband_hz=f+mod,
                               lower_sideband_abs_hz=abs(f-mod))


def spatial(d,separation,span=1.,samples=1001,cross=False):
    # Distinguish two equal axial point responses from one centered source.
    x=np.linspace(-span/2,span/2,samples)
    def profile(z,dx=0):
        t=((x-dx)/z)**2
        first=(2-t)/(1+t)**2.5
        if not cross:
            return first
        u=(x*x+dx*dx)/z**2
        return np.r_[first,(2-u)/(1+u)**2.5]
    y=profile(d,separation/2)+profile(d,-separation/2)
    y/=np.linalg.norm(y)
    def residual(z):
        a=profile(z)
        return np.linalg.norm(y-a*((a@y)/(a@a)))
    result=minimize_scalar(residual,bounds=(.5*d,2*d),method='bounded',
                           options={'xatol':1e-13})
    return dict(cross=cross,d_m=d,separation_m=separation,known_depth=residual(d),
                fitted_depth=min(result.fun,residual(d)),best_depth_m=result.x)


def hollow(radius,inner,f,sigma,d=.1):
    # l=1 response of an unshielded spherical sample in uniform B.
    k=np.sqrt(2j*np.pi*f*MU0*sigma)
    t=k*radius
    i,h=spherical_in,spherical_kn
    y=slope(i,1,t)
    if inner:
        z=k*inner
        ratio=(slope(i,1,z)-1)/(1-slope(h,1,z))*h(1,t)/h(1,z)*i(1,z)/i(1,t)
        y=(y+ratio*slope(h,1,t))/(1+ratio)
    return (radius/d)**3*(1-y)/(2+y)


def sizes():
    for f in (500,5000):
        for metal in ('6061','C110'):
            for a in (.005,.01,.02):
                base=hollow(a,0,f,SIG[metal])
                for void in (0,.5,.8,.9):
                    v=hollow(a,a*void,f,SIG[metal])
                    yield dict(hz=f,metal=metal,radius_mm=a*1000,void_radius_fraction=void,
                               metal_fraction=1-void**3,magnitude=abs(v),
                               phase_deg=np.angle(v,deg=True),relative_complex_change=abs(v/base-1))


def main():
    dest=Path('results/limits')
    dest.mkdir(parents=True,exist_ok=True)
    for name,source in [('geometry',geometry()),('sensors',sensor()),('sizes',sizes()),
            ('spatial',(spatial(d,s,cross=c) for d in DIST for s in (.01,.05,.1) for c in (False,True)))]:
        rows=list(source)
        with (dest/(name+'.csv')).open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows))


if __name__=='__main__':
    main()
