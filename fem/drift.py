"""Local drift projection on Experiment 002 results. Only standard Python."""
import csv
import sys
from math import sqrt
from zipfile import ZipFile
from io import StringIO

W=25e6


def dot(x,y):
    return sum((a.conjugate()*b).real for a,b in zip(x,y))


def sub(x,y):
    return [a-b for a,b in zip(x,y)]


def norm(x):
    return sqrt(dot(x,x))


def measure(read,gap,hz,test=.05):
    def vec(s,w=W):
        return [read[f,w,s,gap]/sqrt(len(hz)) for f in hz]
    lo,hi=.95*W,1.05*W
    cu,al=vec('C110'),vec('6061')
    target=sub(cu,al)
    blank=vec('empty')
    drift=sub(vec('empty',hi),vec('empty',lo))
    # Real inner product on concatenated I/Q channels. Cancel one direction.
    coef=dot(target,drift)/dot(drift,drift)
    axis=sub(target,[coef*x for x in drift])
    center=[(a+b)*.5 for a,b in zip(cu,al)]
    def margin(direction):
        return min(sign*dot(direction,sub(vec(s,w),center))/norm(direction)
                   for sign,s in ((1,'C110'),(-1,'6061')) for w in (W*(1-test),W,W*(1+test)))
    return dict(gap_mm=gap*1e3,hz='+'.join(map(str,hz)),contrast=norm(target),
                max_blank_shift_over_contrast=max(norm(sub(vec('empty',w),blank))
                    for w in (lo,hi))/norm(target),retained=norm(axis)/norm(target),
                raw_margin=margin(target),projected_margin=margin(axis))


def main(path):
    with ZipFile(path) as z:
        rows=csv.DictReader(StringIO(z.read('fields.csv').decode()))
        read={(int(r['frequency']),float(r['plate_S_m']),r['sample'],float(r['gap_m'])):
              complex(float(r['real']),float(r['imag'])) for r in rows
              if r['tag'] in ('plate','alloy') and r['level']=='1'}
    out=[measure(read,g,hz) for g in (.005,.05,.25,.5,1.)
         for hz in [(500,),(5000,),(500,5000)]]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)


if __name__=='__main__':
    main(sys.argv[1])
