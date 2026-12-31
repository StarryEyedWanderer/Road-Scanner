"""021. Add larger single-object alternatives to saved 020 scores."""
from scale import np, CONFIG, sphere, layout, csv, Path, sys, zipfile, decision
from size_fit import jac_object, least_squares, real
import ast


def larger(y,pts,sd,m):
    def loss(q):
        return real(sphere(q[:3],q[3],m,pts)/np.sqrt(2)-y)/sd
    def jac(q):
        return jac_object(q,m,pts)/sd
    best=(np.inf,None)
    for start in ([0,0,0,10],[15,-15,15,12],[-15,15,-15,12]):
        sol=least_squares(loss,start,jac=jac,bounds=([-30,-30,-30,9],[30,30,30,14]),
                          x_scale=[20,20,20,3])
        if sol.success and 2*sol.cost+4*np.log(48)<best[0]:
            best=(2*sol.cost+4*np.log(48),sol.x.tolist())
    if best[1] is None:raise ArithmeticError('No single fit')
    return best


def run(path):
    with zipfile.ZipFile(path) as z:
        rows=list(csv.DictReader(z.read('fits.csv').decode().splitlines()))
    pts=layout('opposed',280)
    for r in rows:
        if (r['array_mm'],r['sd'],r['object_diameter_mm'])!=('280','1e-06','16.0'):continue
        i=int(r['scene'])
        metals,x,scores,pred,pos=[ast.literal_eval(r[k]) for k in ('truth','centers','scores','pred','xyzr')]
        rng=np.random.default_rng(200000+i)
        if len(metals)==1:np.testing.assert_allclose(x[0],rng.uniform(-18,18,3))
        sd=float(r['sd'])
        y=sum(sphere(p,8,m,pts) for p,m in zip(x,metals))/np.sqrt(2)
        y+=sd*(rng.normal(size=(12,2))+1j*rng.normal(size=(12,2)))
        np.testing.assert_allclose(np.sum(abs(y/sd)**2),scores[0],rtol=1e-9)
        alt={}
        for j,m in enumerate((25,58),1):
            score,q=larger(y,pts,sd,m)
            if scores[j] is None or score<scores[j]:
                scores[j]=score
                alt[j]=q
        k=decision(scores,1)
        yield dict(scene=i,n=len(metals),old=len(pred),new=len(CONFIG[k]),
                   label=int(list(CONFIG[k])==metals),radius=alt[k][3] if k in alt else None)


if __name__=='__main__':
    rows=list(run(sys.argv[1]))
    assert len(rows)==96
    for n in (1,2):
        a=[r for r in rows if r['n']==n]
        print(n,len(a),sum(r['old']==n for r in a),sum(r['new']==n for r in a),sum(r['label'] for r in a))
    Path('results').mkdir(exist_ok=True)
    with open('results/021.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
