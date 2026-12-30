"""Small exposed samples, equal metal volume, uniform axial field."""
import csv
import argparse
import math
from pathlib import Path
import model as m
from netgen.occ import Box, Sphere, Pnt, Glue, OCCGeometry

ng=m.ng

def fixture(name,level):
    # All samples have 384 mm^3 of material and centroid at the origin.
    def box(lo,hi):
        return Box(Pnt(*(v*.001 for v in lo)),Pnt(*(v*.001 for v in hi)))
    if name=='block':
        obj=box((-4,-4,-3),(4,4,3))
    else:
        # Remove the positive quadrant from a 12x12 square.
        # Centroid before translation is (-1,-1). Thickness 384/108.
        h=192/108
        if name=='L_flat':
            obj=box((-5,-5,-h),(7,7,h))-box((1,1,-3),(8,8,3))
        elif name=='L_edge':
            obj=box((-5,-h,-5),(7,h,7))-box((1,-3,1),(8,3,8))
        else:
            raise ValueError(name)
    obj.mat('sample')
    obj.maxh=[.002,.00125,.0009][level]
    outer=Sphere(Pnt(0,0,0),.1)
    outer.faces.name='outer'
    air=outer-obj
    air.mat('air')
    mesh=ng.Mesh(OCCGeometry(Glue([air,obj])).GenerateMesh(maxh=.035,grading=.42))
    volume=ng.Integrate(1,mesh,definedon=mesh.Materials('sample'))
    if abs(volume/384e-9-1)>1e-6:
        raise ArithmeticError(volume)
    return mesh


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--levels',type=int,choices=(1,2,3),default=2)
    p.add_argument('--both',action='store_true',help='also solve copper and 5 kHz')
    p.add_argument('--out',type=Path,default=Path('results/shapes.csv'))
    args=p.parse_args()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['shape','level','metal','Hz','center_distance_m','real','imag','magnitude','dofs','residual'])
        for level in range(args.levels):
            for name in ('block','L_flat','L_edge'):
                mesh=fixture(name,level)
                for f in (m.FREQUENCIES if args.both else [500]):
                    for s in (['6061','C110'] if args.both else ['6061']):
                        b,info=m.solve(mesh,f,s,0.)
                        if not info['residual']<1e-6:
                            raise ArithmeticError(info)
                        for g,v in b.items():
                            w.writerow([name,level,s,f,m.PLATE+m.T+g,v.real,v.imag,abs(v),
                                        info['dofs'],info['residual']])
                        out.flush()
                        print(name,level,s,f,abs(b[.05]),info,flush=True)


if __name__=='__main__':
    main()
