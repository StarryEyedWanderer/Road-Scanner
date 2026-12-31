"""017. Can a single sphere mimic the noiseless pair signals from 016?"""
from layout_fit import CONFIG, R, np, sphere, real, layout, scenes, least_squares, csv, Path


def mimic(pts,centers,metals,free):
    target=sum(sphere(x,R,m,pts) for x,m in zip(centers,metals))/np.sqrt(2)
    best=(np.inf,None,None)
    for m in (25,58):
        def residual(q):
            return real(sphere(q[:3],q[3] if free else R,m,pts)/np.sqrt(2)-target)/1e-7
        for x in (centers.mean(axis=0),*centers):
            s=least_squares(residual,np.r_[x,5.4] if free else x,
                bounds=([-30]*3+([2] if free else []),[30]*3+([9] if free else [])))
            if s.success:
                best=min(best,(np.linalg.norm(s.fun),m,s.x[3] if free else R))
    if not np.isfinite(best[0]):raise RuntimeError('No solution')
    return best


if __name__=='__main__':
    rows=[]
    for d in (70,140,280):
        for free in [False,True]:
            group=[]
            for i in range(96):
                metals=CONFIG[i%6]
                if len(metals)!=2:continue
                centers=next(scenes(26000+i,1))
                dist,m,r=mimic(layout('opposed',d),centers,metals,free)
                group.append(dist)
                rows.append(dict(scene=i,array_mm=d,free=free,distance=dist,metal=m,radius=r))
            print(d,free,'median',np.median(group),'under 1 at low/high',sum(x<1 for x in group),sum(x<10 for x in group))
    Path('results').mkdir(exist_ok=True)
    with open('results/017.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
