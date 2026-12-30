"""Checkpointed 3D eddy-current validation and finite-plate comparisons."""
import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import model as m

ng=m.ng
ROOT=Path(__file__).resolve().parent
SAMPLES=('C110','6061')
WALL=m.MATERIAL['6061']


def cases(mode):
    if mode=='smoke':
        yield 'check',0,.10,1e-5,False,[500,5000],[0],['C110']
        yield 'plate',0,.10,1e-5,True,[500],[WALL],['empty',*SAMPLES]
        return
    for level in range(3):
        yield 'check',level,.10,1e-5,False,m.FREQUENCIES,[0],SAMPLES
        yield 'plate',level,.10,1e-5,True,m.FREQUENCIES,[0,WALL],['empty',*SAMPLES]
    # Isolate boundary, gauge and uncertain plate conductivity at medium resolution.
    yield 'domain',1,.17,1e-5,True,m.FREQUENCIES,[WALL],['empty',*SAMPLES]
    yield 'gauge',1,.10,1e-3,True,m.FREQUENCIES,[WALL],['empty',*SAMPLES]
    yield 'alloy',1,.10,1e-5,True,m.FREQUENCIES,[.95*WALL,1.05*WALL],['empty',*SAMPLES]


def solve_case(mesh,folder,tag,level,radius,reg,plate,f,wall,sample):
    path=folder/f'{tag}-{level}-{f}-{wall:g}-{sample}.json'
    if path.exists():
        return json.loads(path.read_text())
    source='dipole' if plate else 'uniform'
    fields,info=m.solve(mesh,f,sample,wall,source,reg=reg)
    if not math.isfinite(info['residual']) or info['residual']>1e-6:
        raise ArithmeticError(f'Check residual: {info}')
    records=[]
    for gap,b in fields.items():
        error=''
        if not plate:
            error=abs(b/m.exact(f,m.MATERIAL[sample],gap+m.PLATE+m.T)-1)
        records.append(dict(tag=tag,level=level,radius=radius,regularizer=reg,
            frequency=f,plate_S_m=wall,sample=sample,gap_m=gap,source=source,
            real=b.real,imag=b.imag,sphere_error=error,**info))
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(records,allow_nan=False))
    tmp.replace(path)
    print(path.stem,'residual %.2g, %.1fs'%(info['residual'],info['seconds']),flush=True)
    return records


def comparisons(rows):
    data={(r['tag'],r['level'],r['frequency'],r['plate_S_m'],r['gap_m'],r['sample']):
          complex(r['real'],r['imag']) for r in rows if r['tag']!='check'}
    def contrast(key):
        return data[key+('C110',)]-data[key+('6061',)]
    for key in sorted(set(k[:-1] for k in data)):
        tag,l,f,w,g=key
        delta=contrast(key)
        bg=data[key+('empty',)] if w else 0j
        ref=('plate',l-1,f,w,g) if tag=='plate' else ('plate',l,f,WALL,g)
        change=''
        if ref+('C110',) in data:
            change=abs(delta-contrast(ref))/max(abs(delta),1e-30)
        yield dict(tag=tag,level=l,frequency=f,plate_S_m=w,gap_m=g,
            cu_minus_blank=abs(data[key+('C110',)]-bg),
            al_minus_blank=abs(data[key+('6061',)]-bg),
            cu_al_real=delta.real,cu_al_imag=delta.imag,
            cu_al_abs=abs(delta),change_relative_to_current=change,
            background_abs=abs(bg))


def write_csv(path,rows):
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report(dest,rows,mode):
    diff=list(comparisons(rows))
    write_csv(dest/'fields.csv',rows)
    write_csv(dest/'contrast.csv',diff)
    lines=['# Stationary 3D coupon test','',
           'Responses are complex secondary Bz divided by the incident field at the sphere center.',
           'These are dimensionless and do not give a detection range or a classification score.','',
           '## Independent uniform-field sphere test','',
           '| Mesh | Frequency (Hz) | Maximum complex relative error |',
           '|---|---|---|']
    checks={}
    for r in rows:
        if r['tag']=='check':
            k=(r['level'],r['frequency'])
            checks[k]=max(checks.get(k,0.),r['sphere_error'])
    for (l,f),err in sorted(checks.items()):
        lines.append(f'| {l} | {f} | {err:.2%} |')
    if mode=='smoke':
        lines.extend(['','Smoke test only. No refinement claim.'])
    else:
        lines.extend(['','## Numerical checks on through-plate contrast','',
          'Worst over all receiver positions. Thresholds are provisional numerical screens.',
          'The domain and gauge comparisons use mesh level 1.','',
          '| Hz | Sphere L2 | L1 to L2 | Domain | Gauge | Alloy sensitivity | Screen |',
          '|---|---|---|---|---|---|---|'])
        for f in m.FREQUENCIES:
            def worst(tag):
                return max(r['change_relative_to_current'] for r in diff
                           if r['frequency']==f and r['tag']==tag and r['plate_S_m']
                           and (tag!='plate' or r['level']==2))
            metrics=[checks[2,f],worst('plate'),worst('domain'),worst('gauge')]
            ok=all(x<tol for x,tol in zip(metrics,[.05,.05,.02,.01]))
            lines.append(f'| {f} | '+' | '.join(f'{v:.2%}' for v in metrics+[worst('alloy')])+
                         (' | within screening tolerances |' if ok else ' | needs refinement |'))
        lines.extend(['','## Finest-mesh material contrast','',
                      'Magnitude of Cu minus Al at equal incident field, before sensor noise.','',
                      '| Frequency (Hz) | Gap (mm) | Bare | Behind plate | Plate / bare |',
                      '|---|---|---|---|---|'])
        finest={(r['frequency'],r['gap_m'],r['plate_S_m']):r['cu_al_abs']
                for r in diff if r['level']==2 and r['tag']=='plate'}
        for f in m.FREQUENCIES:
            for g in m.GAPS:
                a,b=finest[f,g,0],finest[f,g,WALL]
                lines.append(f'| {f} | {1000*g:g} | {a:.4g} | {b:.4g} | {b/max(a,1e-30):.4g} |')
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with ZipFile(dest/'fem-results.zip','w',ZIP_DEFLATED) as archive:
        for name in ['REPORT.md','fields.csv','contrast.csv','manifest.json']:
            archive.write(dest/name,name)
    print('\n'.join(lines))
    print(dest/'fem-results.zip')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    dest=args.out or Path('results')/('fem-'+args.mode)
    folder=dest/'cases'
    folder.mkdir(exist_ok=True,parents=True)
    manifest=dest/'manifest.json'
    metadata=dict(mode=args.mode,ngsolve=ng.__version__,python=platform.python_version(),
                  materials_S_m=m.MATERIAL,sha256=hashlib.sha256(
                  (ROOT/'model.py').read_bytes()+(ROOT/'study.py').read_bytes()).hexdigest())
    if manifest.exists() and json.loads(manifest.read_text())!=metadata:
        parser.error('Changed configuration. Select a new --out folder.')
    manifest.write_text(json.dumps(metadata,indent=2))
    rows=[]
    for tag,level,radius,reg,plate,frequencies,walls,samples in cases(args.mode):
        mesh=m.mesh_for(level,plate,radius)
        volume=ng.Integrate(1,mesh,definedon=mesh.Materials('sample'))
        if abs(volume/(4*math.pi*m.A**3/3)-1)>.005:
            raise ValueError('Mesh volume check failed')
        print(tag,level,mesh.ne,'elements',flush=True)
        for f in frequencies:
            for w in walls:
                for sample in samples:
                    if sample=='empty' and not w:
                        continue
                    rows.extend(solve_case(mesh,folder,tag,level,radius,reg,plate,f,w,sample))
    report(dest,rows,args.mode)


if __name__=='__main__':
    main()
