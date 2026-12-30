"""Experiment 005. Run python fem/identifiability.py results/shapes-full.csv.

Uses the 36-solve shapes.py --levels 3 --both CSV. Each query is compared
to the nearest available template at its known distance (Euclidean norm).
Catalog is a numerical consistency check only. Leave_pose holds out one
configuration, leave_family holds out both L orientations together or the
block. The two metals, three poses and five distances have equal weight.
No new sensor noise, background, calibration error or shielding is modeled.
Scores are descriptive and do not estimate population-level accuracy.

The separate sphere calculation assumes a uniform field, an isolated
nonmagnetic sphere, quasistatic response and axial point observations.
Radius and center distance scale together by sqrt(sigma1/sigma2), leaving
both r/d and sigma*r^2 invariant. That is an exact model ambiguity when
distance is unknown. A second collinear receiver a fixed distance h farther
away gives amplitude ratio (d/(d+h))^3, which determines d for this special
case. Do not apply that ratio unchanged to irregular or mixed objects.
"""
import cmath
import csv
import itertools
import math
import sys
from collections import Counter

SHAPES=('block','L_flat','L_edge')
METALS=('6061','C110')
GAPS=(.017,.062,.262,.512,1.012)
TONES=(500,5000)
KEYS=list(itertools.product(SHAPES,METALS,GAPS))


def read(path):
    data={}
    with open(path, newline='') as file:
        for row in csv.DictReader(file):
            key=(row['shape'],row['metal'],float(row['center_distance_m']),
                 int(row['Hz']),int(row['level']))
            z=complex(float(row['real']),float(row['imag']))
            if (key in data or not math.isfinite(abs(z)) or abs(z)==0 or
                not math.isclose(abs(z),float(row['magnitude']),rel_tol=1e-9)):
                raise ValueError(key)
            data[key]=z
    if set(data)!=set(itertools.product(SHAPES,METALS,GAPS,TONES,range(3))):
        raise ValueError('Expected exactly 36 solves x 5 positions')
    return data


def signature(data,key,l,mode):
    a,b=(data[(*key,f,l)] for f in TONES)
    if mode=='amp500':return (abs(a),)
    if mode=='amp5000':return (abs(b),)
    if mode=='phase500':return (a/abs(a),)
    if mode=='phase5000':return (b/abs(b),)
    if mode=='ratio':return (abs(b/a),)
    if mode=='dual':return (a,b)
    if mode=='unit_dual':
        norm=math.hypot(abs(a),abs(b))
        return (a/norm,b/norm)
    raise ValueError(mode)


def distance(a,b):
    return math.hypot(*(abs(i-j) for i,j in zip(a,b)))


def classify(data,l,mode,split):
    wrong=Counter()
    for k in KEYS:
        s,m,d=k
        if split=='catalog':
            train=[j for j in KEYS if j[2]==d]
        elif split=='leave_pose':
            train=[j for j in KEYS if j[2]==d and j[0]!=s]
        elif split=='leave_family':
            train=[j for j in KEYS if j[2]==d and j[0].split('_')[0]!=s.split('_')[0]]
        else:
            raise ValueError(split)
        # Catalog uses previous mesh templates. Other splits hold out geometry.
        ref=l-1 if split=='catalog' else l
        x=signature(data,k,l,mode)
        scores={metal:min(distance(x,signature(data,j,ref,mode))
                          for j in train if j[1]==metal) for metal in METALS}
        if scores[m]>=scores[METALS[1-METALS.index(m)]]:
            wrong[s,m]+=1
    return len(KEYS)-sum(wrong.values()),wrong


def sphere(f,sigma,r,d):
    # Exact exterior secondary Bz / uniform incident field. Nonmagnetic sphere.
    u=r*cmath.sqrt(2j*math.pi*f*4e-7*math.pi*sigma)
    return (r/d)**3*(3/u/cmath.tanh(u)-3/u**2-1)


def scaling():
    k=math.sqrt(25/58)
    errors=[]
    for i in range(101):
        f=10**(1+4*i/100)
        a=sphere(f,25e6,.005,.062)
        b=sphere(f,58e6,k*.005,k*.062)
        errors.append(abs(a-b)/abs(a))
    return k,max(errors)


def main(path):
    data=read(path)
    for f in TONES:
        print(f,'Hz max mesh changes',*[max(abs(data[(*k,f,l-1)]/data[(*k,f,l)]-1)
                                            for k in KEYS) for l in (1,2)])
    print('Correct out of 30. Five positions per configuration are correlated.')
    for l in (1,2):
        print('mesh',l,'catalog / leave pose / leave shape family')
        for mode in ('amp500','amp5000','phase500','phase5000','ratio','dual','unit_dual'):
            print(mode,*[classify(data,l,mode,split)[0]
                for split in ('catalog','leave_pose','leave_family')])
    print('Unit dual family errors:',classify(data,2,'unit_dual','leave_family')[1])
    print('500 Hz amplitude family errors:',classify(data,2,'amp500','leave_family')[1])
    k,err=scaling()
    print('Sphere scale and largest numerical discrepancy:',k,err)
    # A fixed separation is not rescaled with the sample.
    for sigma,scale in [(25e6,1.),(58e6,k)]:
        r,d,h=.005*scale,.062*scale,.02
        ratio=abs(sphere(500,sigma,r,d+h)/sphere(500,sigma,r,d))
        estimate=h/(ratio**(-1/3)-1)
        if not math.isclose(estimate,d,rel_tol=1e-10):
            raise AssertionError('Range inversion failed')
        print('sphere sigma, second/first, inferred distance (m):',sigma,ratio,estimate)


if __name__=='__main__':
    main(sys.argv[1])
