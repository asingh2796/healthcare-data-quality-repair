#!/usr/bin/env python3
"""Download public data and reproduce all V6 analyses (Python 3.11+).
Run in the extracted folder: python DQ_V6_Run.py
Use --offline if inputs already exist; --prepare-only downloads/extracts/validates only.
Fresh runs take several minutes or longer depending on CPU, internet and storage.
"""
import argparse, concurrent.futures, hashlib, json, os, pathlib, subprocess, sys, urllib.request, zipfile, io
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import DQ_V5_NHANES_Verification as nh
import pandas as pd, numpy as np, scipy, sklearn
ROOT=pathlib.Path(__file__).resolve().parent
DIAB='https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip'
SUPPORT='https://archive.ics.uci.edu/static/public/880/data.csv'
MORT='https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/'
ICU='https://physionet.org/files/challenge-2012/1.0.0/'
def fetch(rel,url,offline,member=None):
    dst=ROOT/rel;dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        if offline:raise FileNotFoundError(dst)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=180) as r: raw=r.read()
                if member is not None:
                    with zipfile.ZipFile(io.BytesIO(raw)) as z: raw=z.read(member)
                if len(raw)<100 or raw.lstrip().startswith(b'<'):raise ValueError('Unexpected response '+url)
                tmp=dst.with_suffix(dst.suffix+'.tmp');tmp.write_bytes(raw);tmp.replace(dst);break
            except Exception:
                if attempt==2:raise
    raw=dst.read_bytes()
    print('INPUT',rel,len(raw),flush=True)
    return dict(file=str(rel),url=url,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--offline',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    jobs=[('inputs/diabetic_data.csv',DIAB,args.offline,'diabetic_data.csv'),('inputs/support2_uci.csv',SUPPORT,args.offline,None)]
    for year in range(2005,2014,2):
        name=f'NHANES_{year}_{year+1}_MORT_2019_PUBLIC.dat'
        jobs.append(('mortality_inputs/'+name,MORT+name,args.offline,None))
    for s in 'abc':
        for name in (f'set-{s}.tar.gz',f'Outcomes-{s}.txt'):
            jobs.append(('physionet_inputs/'+name,ICU+name,args.offline,None))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        sources=list(pool.map(lambda j:fetch(*j),jobs))
    sources+= [dict(d,file='nhanes_inputs/'+d['file']) for d in nh.acquire(ROOT/'nhanes_inputs',args.offline)]
    expected=json.loads((ROOT/'source_hashes_tested.json').read_text())
    hashes={x['file']:x['sha256'] for x in expected}
    differences=[x['file'] for x in sources if hashes.get(x['file'])!=x['sha256']]
    if differences:raise RuntimeError('Input source differs from tested version: '+', '.join(differences)+'. Verify source changes before analysis.')
    (ROOT/'source_manifest.json').write_text(json.dumps(dict(sources=sources,versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)),indent=2))
    subprocess.run([sys.executable,str(ROOT/'v6_icu_fast.py')],cwd=ROOT,check=True)
    from DQ_V6_Calibrated import diabetes,support,icu,nhanes
    for name,loader,n in [('diabetes',diabetes,14000),('support',support,9105),('icu',icu,12000),('nhanes',nhanes,26795)]:
        parts,_=loader();actual=sum(len(p[1]) for p in parts);assert actual==n,(name,actual,n)
        print(name,[(len(p[1]),int(p[1].sum())) for p in parts],flush=True)
    if args.prepare_only:return
    for script,extra in [('DQ_V6_Calibrated.py',['--output','v6_calibrated']),('v6_stage.py',[]),('v6_natural_mismatch.py',[]),('v6_gate.py',[]),('v6_matched.py',[])]:
        subprocess.run([sys.executable,str(ROOT/script),*extra],cwd=ROOT,check=True)
    print('All analyses completed. See output folders and README.',flush=True)
if __name__=='__main__':main()
