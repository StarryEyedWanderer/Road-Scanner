"""023. Fit one sphere to noiseless mixed pairs with axial or vector readout."""
from twins import np, kernel, response, layout, scenes, least_squares, real, csv, Path

TONES=(500,5000)
MODES=('axial','shared','vector')


def field(q,m,pts,mode):
    k=kernel(q[:3],pts)
    if mode=='axial': k=k[:,2:]
    return k[:,:,None]*response(q[3],m,TONES)/np.sqrt(6 if mode=='shared' else 2)


def grad(q,m,pts,mode):
    v=pts-q[:3]
    h=np.sum(v*v,axis=1)
    z=v[:,2]
    e=np.eye(3)
    # Derivative with respect to center of (3 v_i v_z - r^2 delta_iz)/(2 r^5).
    vv=v[:,:,None]*v[:,None,:]
    g=1.5/h[:,None,None]**2.5*((5*z/h)[:,None,None]*vv-z[:,None,None]*e
                 -v[:,:,None]*e[2]-e[2,:,None]*v[:,None,:])
    if mode=='axial':g=g[:,2:,:]
    a=g[:,:,None,:]*response(q[3],m,TONES)[None,None,:,None]/np.sqrt(6 if mode=='shared' else 2)
    step=np.array([0.,0.,0.,1e-4])
    b=(field(q+step,m,pts,mode)-field(q-step,m,pts,mode))/2e-4
    j=np.column_stack([a.reshape(-1,3),b.ravel()])
    return np.vstack([j.real,j.imag])


def alternative(i,r,mode):
    pts=layout('opposed',280)
    x=next(scenes(221000+i,1))
    y=sum(field(np.r_[p,r],m,pts,mode) for p,m in zip(x,[25,58]))
    best=(np.inf,None)
    for m in (25,58):
        def residual(q):return real(field(q,m,pts,mode)-y)/1e-6
        for p in (x.mean(axis=0),*x):
            s=least_squares(residual,np.r_[p,r*2**(1/3)],jac=lambda q:grad(q,m,pts,mode)/1e-6,
                            bounds=([-30]*3+[2],[30]*3+[14]),x_scale=[20,20,20,3])
            if s.success:best=min(best,(np.linalg.norm(s.fun),m))
    if best[1] is None:raise ArithmeticError('No single fit')
    return best


if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    with open('results/023.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pair_diameter','mode','scene','separation','single_metal'])
        for r in (6.,8.):
            for mode in MODES:
                vals=[]
                for i in range(1,48,3):
                    d,m=alternative(i,r,mode)
                    w.writerow([2*r,mode,i,d,m])
                    vals.append(d)
                print(2*r,mode,np.percentile(vals,[0,50,100]),flush=True)
