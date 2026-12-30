"""Dimensionless secondary field under unit uniform drive, distances in mm."""
import numpy as np

TONES=(500,5000)
MANY=(100,250,500,1000,2000,5000,10000,20000)
MAT=(25.,58.)  # MS/m


def receivers(n,kind='mixed'):
    """Nested synthetic sample coordinates. 1 and 2 are on the axis."""
    if kind=='line':
        return np.array([[v,0.,0.] for v in np.linspace(-40,40,n)]) if n>1 else np.zeros((1,3))
    pts=[[0.,0.,0.],[0.,0.,-20.],[35.,0.,0.],[0.,35.,0.],[-25.,-24.,0.]]
    for j in range(5,n):
        r=45 if j%2 else 22
        pts.append([r*np.cos(2.4*j),r*np.sin(2.4*j),0.])
    return np.array(pts[:n])


def response(radius,conductivity,freq):
    # Uniform field response of isolated sphere. mm² * MS/m cancels in u².
    u=radius*np.sqrt(2j*np.pi*np.asarray(freq)*(4e-7*np.pi)*conductivity)
    return radius**3*(3/u/np.tanh(u)-3/u**2-1)


def kernel(xyz,points):
    v=points-np.asarray(xyz)
    r=np.linalg.norm(v,axis=-1)
    h=v/r[...,None]
    return (3*h[...,2,None]*h-[0.,0.,1.])/(2*r[...,None]**3)


def sphere(xyz,radius,conductivity,points,freq=TONES):
    return kernel(xyz,points)[...,2,None]*response(radius,conductivity,freq)


def real(a):
    return np.r_[a.real.ravel(),a.imag.ravel()]


def jacobian(fn,p,scales,step=1e-5):
    cols=[]
    for v in np.diag(scales)*step:
        cols.append(real(fn(p+v)-fn(p-v))/(2*step))
    return np.array(cols).T


def rank_stats(J,tol=1e-7):
    s=np.linalg.svd(J,compute_uv=False)
    rank=int((s>s[0]*tol).sum()) if s[0] else 0
    return dict(coordinates=J.shape[0],unknowns=J.shape[1],rank=rank,
                smallest_over_largest=float(s[-1]/s[0]) if rank==J.shape[1] else 0.)


def scenarios(points,freq,step=1e-5):
    base=np.array([8.,-11.,60.,5.,35.])
    scale=np.array([10.,10.,10.,1.,10.])
    def at(p):
        return sphere(p[:3],p[3],p[4],points,freq)
    def axial(p):
        return at(np.r_[0.,0.,p])
    def pair(p):
        return at(p[:5])+at(p[5:])
    def background(p):
        # A remote single-mode proxy with uncertain complex amplitude per tone.
        return at(p[:5])+1e-4*(p[5::2]+1j*p[6::2])
    def gain(p):
        return p[5]*at(p[:5])
    cases=[('A_axis',axial,base[2:],scale[2:]),('B_xyz',at,base,scale),
           ('D_two',pair,np.r_[base,[-21.,13.,74.,4.,48.]],np.tile(scale,2)),
           ('E_offset',background,np.r_[base,np.zeros(2*len(freq))],
            np.r_[scale,np.ones(2*len(freq))]),
           ('E_gain',gain,np.r_[base,1.],np.r_[scale,.1])]
    for name,fn,p,s in cases:
        yield name,rank_stats(jacobian(fn,p,s,step))
    # C: symmetric complex tensor at known position for one frequency.
    # Each independent drive reads a column. Off-diagonal terms are shared.
    for axes in (1,2,3):
        def tensor(p):
            h=p[:6]+1j*p[6:]
            M=np.array([[h[0],h[3],h[4]],[h[3],h[1],h[5]],[h[4],h[5],h[2]]])
            return kernel(base[:3],points)@M[:,:axes]
        yield 'C_tensor_'+str(axes),rank_stats(jacobian(tensor,np.zeros(12),np.ones(12),step))


def motion(length,speed_mph,rate,mode):
    # Model a constant-speed translation during a fixed observation width.
    # Static sphere approximation at each instant. No transient currents.
    v=speed_mph*447.04
    seconds=length*1000/v
    samples=int(seconds*rate)
    t=(np.arange(samples)-(samples-1)/2)/rate
    pts=receivers(4)
    phase=np.exp(2j*np.pi*t[:,None]*TONES)
    def obs(p):
        r=pts[None,:,:]-np.stack([p[0]+v*t,p[1]+0*t,p[2]+0*t],axis=-1)[:,None,:]
        y=kernel(np.zeros(3),r)[...,2,None]*response(p[3],p[4],TONES)/np.sqrt(2)
        a=np.real((y*phase[:,None,:]).sum(axis=2))
        if mode=='average':
            return a.T@phase.conj()/samples
        return a
    p=np.array([8.,-11.,60.,5.,35.])
    y=obs(p)
    j=jacobian(obs,p,[10.,10.,10.,1.,10.])
    return dict(seconds=seconds,samples=samples,peak=float(np.max(abs(y))),
                **rank_stats(j))


def random_ranks(seed,count):
    """Check rank stability across different isolated and separated samples."""
    rng=np.random.default_rng(seed)
    for index in range(count):
        def sample():
            return np.r_[rng.uniform(-20,20,2),rng.uniform(45,95),
                         rng.uniform(3,6),rng.uniform(25,58)]
        a,b=sample(),sample()
        while np.linalg.norm(a[:3]-b[:3])<30:
            b=sample()
        scales=[10.,10.,10.,1.,10.]
        for n in (3,4,5,6,8):
            pts=receivers(n)
            for f in ((500,),TONES):
                def one(p):
                    return sphere(p[:3],p[3],p[4],pts,f)
                def two(p):
                    return one(p[:5])+one(p[5:])
                for label,fn,p,s in [('B',one,a,scales),('D',two,np.r_[a,b],scales*2)]:
                    stats=rank_stats(jacobian(fn,p,s))
                    yield dict(scene=index,case=label,points=n,tones=len(f),**stats)
