"""002b: held-out plate conductivity and larger-domain checks."""
import csv
import hashlib
import json
import platform
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from drift import W, measure
from study import solve_case, write_csv, m, ng

ROOT=Path(__file__).resolve().parent


def summarize(rows):
    values={(r['tag'],r['frequency'],r['plate_S_m'],r['sample'],r['gap_m']):
            complex(r['real'],r['imag']) for r in rows}
    output=[]
    for gap in m.GAPS:
        for hz in [(500,),(5000,),(500,5000)]:
            def delta(tag,f):
                return (values[tag,f,W,'C110',gap]-values[tag,f,W,'6061',gap])
            def change(tag):
                return max(abs(delta(tag,f)/delta('fine',f)-1) for f in hz)
            stats=dict(mesh_change=change('medium'),domain_change=change('large'))
            for tag in ['medium','fine']:
                data={k[1:]:v for k,v in values.items() if k[0]==tag}
                output.append(dict(mesh=tag,**measure(data,gap,hz,test=.025),**stats))
    return output


def main():
    dest=Path('results/fem-recheck')
    folder=dest/'cases'
    folder.mkdir(parents=True,exist_ok=True)
    manifest=dest/'manifest.json'
    metadata=dict(python=platform.python_version(),ngsolve=ng.__version__,
        sha256=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in
                             ('model.py','study.py','drift.py','recheck.py'))).hexdigest())
    if manifest.exists() and json.loads(manifest.read_text())!=metadata:
        raise RuntimeError('Configuration changed. Rename results/fem-recheck before starting.')
    manifest.write_text(json.dumps(metadata,indent=2))
    rows=[]
    for tag,l,radius in [('medium',1,.10),('fine',2,.10),('large',2,.17)]:
        mesh=m.mesh_for(l,True,radius)
        print(tag,mesh.ne,'elements',flush=True)
        for f in m.FREQUENCIES:
            grid=[(W,s) for s in ('C110','6061')]
            if tag!='large':
                grid.extend((w*W,'empty') for w in (.95,1.,1.05))
                grid.extend((w*W,s) for w in (.975,1.025) for s in ('C110','6061'))
            for wall,sample in grid:
                rows.extend(solve_case(mesh,folder,tag,l,radius,1.e-5,True,f,wall,sample))
    write_csv(dest/'fields.csv',rows)
    write_csv(dest/'margins.csv',summarize(rows))
    with ZipFile(dest/'recheck.zip','w',ZIP_DEFLATED) as archive:
        for name in ('manifest.json','fields.csv','margins.csv'):
            archive.write(dest/name,name)
    print(dest/'recheck.zip')


if __name__=='__main__':
    main()
