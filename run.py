"""Checkpointed CPU experiment driver. Run from the repository root."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'

import numpy as np
import sklearn
from bench import trial
from location import locate
from physics import quick_tables


def save_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def job(args):
    dest, params = args
    if not dest.exists():
        rows = list(trial(*params))
        if not params[-1] and params[-2]==2.:
            rows.extend(locate(*params[:4]))
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(dest)
    return json.loads(dest.read_text())


def summarize(rows):
    groups = defaultdict(list)
    fields = ['null','gap_m','noise','wall_mm','shift','method','arm']
    table = {}
    for r in rows:
        key = tuple(r[k] for k in fields)
        groups[key].append(r)
        table[(*key,r['seed'])] = r['auc']
    for key, items in sorted(groups.items()):
        def vec(method,arm):
            return np.array([table[(*key[:-2],method,arm,r['seed'])] for r in items])
        method,arm = key[-2:]
        auc = vec(method,arm)
        out = dict(zip(fields,key))
        out.update(seeds=len(items),auc=auc.mean(),sd=auc.std(ddof=1) if len(auc)>1 else '',
                   accuracy=np.mean([r['accuracy'] for r in items]),
                   bg_rmse=np.mean([r['bg_rmse'] for r in items]))
        for name,delta in [('vs_low',auc-vec(method,'low')),
                           ('vs_high',auc-vec(method,'high')),
                           ('vs_raw',auc-vec('raw',arm))]:
            out[name] = delta.mean()
            out[name+'_se'] = delta.std(ddof=1)/np.sqrt(len(delta)) if len(delta)>1 else ''
        yield out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seeds',type=int)
    parser.add_argument('--n',type=int)
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    small=a.mode=='smoke'
    n=a.n if a.n is not None else (500 if small else 5000)
    seeds=a.seeds if a.seeds is not None else (1 if small else 10)
    if n<200 or seeds<1 or a.workers<1:
        parser.error('n >= 200, seeds and workers >= 1')
    dest=a.out or Path('results')/a.mode
    dest.mkdir(exist_ok=True,parents=True)
    digest=hashlib.sha256(b''.join(Path(p).read_bytes() for p in
                                   ['physics.py','bench.py','location.py','run.py'])).hexdigest()
    meta=dict(code=digest,python=platform.python_version(),numpy=np.__version__,
              sklearn=sklearn.__version__,mode=a.mode,n=n,seeds=seeds)
    manifest=dest/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=meta:
        parser.error('Different software or run configuration. Choose another --out directory.')
    manifest.write_text(json.dumps(meta,indent=2))
    save_csv(dest/'physics.csv',list(quick_tables()))
    grid=([.05],[.03],[2.]) if small else ([.005,.05,.25,.5,1.],[.003,.03],[0.,2.])
    params=[(seed,n,g,s,w,False) for seed,g,s,w in
            itertools.product(range(seeds),*grid)]
    params.extend((seed,n,.05,.03,2.,True) for seed in range(seeds))
    jobs=[(dest/('case_%04d.json'%i),p) for i,p in enumerate(params)]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,block in enumerate(pool.map(job,jobs),1):
            rows.extend(block)
            print(f'{i}/{len(jobs)} cases (including resumed)',flush=True)
    locations=[r for r in rows if 'mae_mm' in r]
    rows=[r for r in rows if 'auc' in r]
    save_csv(dest/'location.csv',locations)
    save_csv(dest/'scores.csv',rows)
    summary=list(summarize(rows))
    save_csv(dest/'summary.csv',summary)
    lines=['# Synthetic benchmark', '',f'{seeds} seeds, {n} samples per split. AUC, chance = 0.5.',
           'Two independent test sets per seed. Values are model outcomes only.', '',
           '| Gap (m) | Noise | Wall (mm) | Background | Low | High | Dual equal | Dual extra | Dual raw | Dual linear | Dual clean* |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    idx={(r['gap_m'],r['noise'],r['wall_mm'],r['shift'],r['method'],r['arm']):r['auc']
         for r in summary if not r['null']}
    for key in sorted(set(k[:4] for k in idx)):
        values=[idx[(*key,'neural',arm)] for arm in ['low','high','dual_equal','dual_extra']]
        values.extend(idx[(*key,m,'dual_equal')] for m in ['raw','linear','oracle_bg'])
        lines.append('| '+' | '.join(map(str,(*key[:3],['same','shifted'][key[3]])))+
                     ' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    null=np.mean([r['auc'] for r in summary if r['null']])
    lines.extend(['','First four AUC columns use neural subtraction. Last three use equal-budget dual.',
                  'Clean* removes the background exactly but keeps sensor noise. It is a comparator.',
                  f'Null control mean across correlated arms and splits = {null:.3f}.',
                  'See summary.csv for paired differences and seed uncertainty.'])
    lines.extend(['','## One-dimensional localization','',
                  'Mean absolute error in mm across seeds, 2 mm sheet. Lower is better.',
                  '','| Gap (m) | Noise | Background | Center | Linear | Neural | Known model + clean background |',
                  '|---|---|---|---|---|---|---|'])
    groups=defaultdict(list)
    for r in locations:
        groups[r['gap_m'],r['noise'],r['shift'],r['method']].append(r['mae_mm'])
    for g,s,i in sorted(set(k[:3] for k in groups)):
        values=[np.mean(groups[g,s,i,m]) for m in ('center','linear','neural','oracle_grid')]
        lines.append(f"| {g} | {s} | {['same','shifted'][i]} | "+
                     ' | '.join(f'{v:.2f}' for v in values)+' |')
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Report:',dest/'REPORT.md')


if __name__=='__main__':
    main()
