"""010: sample uniform-drive FEM currents at off-axis points. NGSolve environment."""
import hashlib
import json
from pathlib import Path
import sys
import time
import math
import model as m
from shapes import fixture

ng=m.ng
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'exp006'))
from models import receivers, np

CENTERS=[[0,0,62],[12,-9,48],[-14,8,76],[9,15,88]]


def sample(mesh,f,metal,locations):
    # Uniform-drive weak form from 002, no plate. Observations in meters.
    start=time.monotonic()
    space=ng.HCurl(mesh,type1=True,order=2,complex=True,dirichlet='outer')
    u,v=space.TnT()
    x,y,z=ng.x,ng.y,ng.z
    sigma=mesh.MaterialCF({'sample':m.MATERIAL[metal]},default=0.)
    primary=ng.CF((-y,x,0))*.5
    jw=2j*math.pi*f
    a=ng.BilinearForm(space,symmetric=True)
    a+=(ng.curl(u)*ng.curl(v)+(jw*m.MU*sigma+1.e-5)*(u*v))*ng.dx
    b=ng.LinearForm(space)
    b+=-jw*m.MU*sigma*(primary*v)*ng.dx
    a.Assemble()
    b.Assemble()
    g=ng.GridFunction(space)
    g.vec.data=a.mat.Inverse(space.FreeDofs(),inverse='sparsecholesky')*b.vec
    res=b.vec.CreateVector()
    res.data=b.vec-a.mat*g.vec
    res.data=ng.Projector(space.FreeDofs(),True)*res
    rel=ng.Norm(res)/ng.Norm(b.vec)
    if not rel<1e-6:
        raise ArithmeticError(rel)
    current=-jw*sigma*(primary+g)
    readings=[]
    for point in locations:
        dx,dy,dz=[float(p)-c for p,c in zip(point,(x,y,z))]
        integrand=(current[0]*dy-current[1]*dx)/(dx*dx+dy*dy+dz*dz)**1.5
        val=complex(1e-7*ng.Integrate(integrand,mesh,definedon=mesh.Materials('sample'),order=6))
        readings.append([val.real,val.imag])
    return dict(field=readings,seconds=time.monotonic()-start,residual=rel,dofs=space.ndof)


def main(out,small):
    out.mkdir(exist_ok=True,parents=True)
    centers=CENTERS[:1] if small else CENTERS
    pts=receivers(12)
    paths=[ROOT/'fem'/s for s in ('offaxis.py','model.py','shapes.py')]+[ROOT/'exp006/models.py']
    spec=dict(quick=small,ngsolve=ng.__version__,centers=centers,points=pts.tolist(),
              sha256=hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest())
    meta=out/'physics.json'
    if meta.exists() and json.loads(meta.read_text())!=spec:
        raise RuntimeError('Changed physics. Rename the prior results folder first.')
    meta.write_text(json.dumps(spec,indent=2))
    locations=np.vstack([(pts-c)*.001 for c in centers])
    for level in ([0] if small else [1,2]):
        for name in (['block'] if small else ['block','L_flat','L_edge']):
            mesh=None
            for metal in (['6061'] if small else ['6061','C110']):
                for f in m.FREQUENCIES:
                    path=out/f'{name}-{metal}-{f}-{level}.json'
                    if path.exists():continue
                    if mesh is None:mesh=fixture(name,level)
                    r=sample(mesh,f,metal,locations)
                    tmp=path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(r,allow_nan=False))
                    tmp.replace(path)
                    print(path.name,round(r['seconds'],1),'s',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2]=='quick')
