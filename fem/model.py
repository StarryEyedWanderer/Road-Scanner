"""Stationary, nonmagnetic, magnetoquasistatic coupon in SI units."""
import cmath
import math
import time
import ngsolve as ng
from netgen.occ import Box, Sphere, Pnt, Glue, OCCGeometry

MU = 4e-7*math.pi
A = .005
PLATE = .010
T = .002
MATERIAL = {'empty':0., 'C110':58e6, '6061':25e6}
FREQUENCIES = (500, 5000)
GAPS = (.005,.05,.25,.5,1.)


def exact(f,sigma,d):
    # Axial secondary B divided by the applied uniform field, exp(+i wt).
    u = A*cmath.sqrt(2j*math.pi*f*MU*sigma)
    return (A/d)**3*(3/(u*cmath.tanh(u))-3/u**2-1)


def mesh_for(level, plate=True, radius=.10):
    # The plate volume can also be assigned conductivity zero (matched control).
    ball=Sphere(Pnt(0,0,0),A)
    ball.mat('sample')
    ball.maxh=[.0026,.0017,.0011,.0008][level]
    shell=Sphere(Pnt(0,0,0),radius)
    shell.faces.name='outer'
    air=shell-ball
    parts=[ball]
    if plate:
        slab=Box(Pnt(-.014,-.014,PLATE),Pnt(.014,.014,PLATE+T))
        slab.mat('plate')
        slab.maxh=[.0035,.00225,.0016,.0011][level]
        air=air-slab
        parts.append(slab)
    air.mat('air')
    geo=OCCGeometry(Glue([air]+parts))
    mesh=ng.Mesh(geo.GenerateMesh(maxh=.035,grading=.42))
    mesh.Curve(2)
    assert mesh.Boundaries('outer').Mask().NumSet() > 0
    return mesh


def solve(mesh, f, sample, wall, source='uniform', order=2, reg=1.e-5):
    start=time.monotonic()
    space=ng.HCurl(mesh,type1=order>=2,order=order,complex=True,dirichlet='outer')
    u,v=space.TnT()
    sigma=mesh.MaterialCF({'sample':MATERIAL[sample],'plate':wall},default=0.)
    # Applied vector potential normalized by incident Bz at sphere center.
    x,y,z=ng.x,ng.y,ng.z
    incident=ng.CF((-y,x,0))*.5
    if source=='dipole':
        d=.032
        # Analytic source in air above the plate. Only evaluated on conductors.
        incident=incident*d**3/(x*x+y*y+(z-d)**2)**1.5
    elif source!='uniform':
        raise ValueError(source)
    w=2*math.pi*f
    coef=1j*w*MU*sigma
    a=ng.BilinearForm(space,symmetric=True)
    a+=(ng.curl(u)*ng.curl(v)+(coef+reg)*(u*v))*ng.dx
    b=ng.LinearForm(space)
    b+=-coef*(incident*v)*ng.dx
    a.Assemble()
    b.Assemble()
    g=ng.GridFunction(space)
    g.vec.data=a.mat.Inverse(space.FreeDofs(),inverse='sparsecholesky')*b.vec
    residual=b.vec.CreateVector()
    residual.data=b.vec-a.mat*g.vec
    residual.data=ng.Projector(space.FreeDofs(),True)*residual
    rel=ng.Norm(residual)/max(ng.Norm(b.vec),1e-40)
    # Biot-Savart from both objects, including the change in plate currents.
    current=-1j*w*sigma*(incident+g)
    fields={}
    for gap in GAPS:
        dz=PLATE+T+gap-z
        kernel=(x*current[1]-y*current[0])/(x*x+y*y+dz*dz)**1.5
        bz=0j
        for region in ('sample','plate'):
            if region in mesh.GetMaterials():
                bz+=1.e-7*ng.Integrate(kernel,mesh,definedon=mesh.Materials(region),order=6)
        fields[gap]=complex(bz)
    return fields,dict(dofs=space.ndof,elements=mesh.ne,residual=rel,seconds=time.monotonic()-start)
