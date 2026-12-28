"""NHANES public XPORT loading utilities extracted from earlier V5 code; only used for V6 inputs."""
import concurrent.futures, hashlib, urllib.request
import numpy as np
import pandas as pd
WAVES=[(2005,"D"),(2007,"E"),(2009,"F"),(2011,"G"),(2013,"H")]
def acquire(directory, offline=False):
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    for year,s in WAVES:
        for base in ("DEMO","DIQ","GHB","BPQ","TCHOL","BMX","HIQ","WHQ",
                     "BPXO" if s=="L" else "BPX"):
            name=f"{base}_{s}.xpt"
            jobs.append((name,f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}"))
    def fetch(job):
        name,url=job; path=directory/name
        if not path.exists():
            if offline: raise FileNotFoundError(path)
            error=None
            for _ in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=90) as response: raw=response.read()
                    if not raw.startswith(b"HEADER RECORD"): raise ValueError(f"Not SAS XPORT: {url}")
                    temp=path.with_suffix(".tmp")
                    temp.write_bytes(raw); temp.replace(path)
                    break
                except Exception as exc: error=exc
            else: raise RuntimeError(f"Download failed: {url}") from error
        raw=path.read_bytes()
        if not raw.startswith(b"HEADER RECORD"): raise ValueError(f"Invalid cached file: {path}")
        return {"file":name,"url":url,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(fetch,jobs))

def read(directory,base,s,cols,optional=()):
    path=directory/f"{base}_{s}.xpt"
    d=pd.read_sas(path,format="xport")
    if d.SEQN.duplicated().any(): raise ValueError(f"Duplicate participant IDs in {path}")
    missing=set(cols)-set(d.columns)-set(optional)
    if missing: raise ValueError(f"Missing required columns in {path}: {missing}")
    return d[[k for k in cols if k in d.columns]]

def load_wave(directory,s):
    a=read(directory,"DEMO",s,["SEQN","RIDAGEYR","RIAGENDR","RIDRETH1","DMDEDUC2","INDFMPIR",
                              "RIDEXPRG","WTMEC2YR","SDMVSTRA","SDMVPSU"])
    for base,cols,optional in [
        ("BMX",["BMXBMI","BMXWAIST"],[]),("HIQ",["HIQ011"],[]),
        ("DIQ",["DIQ010"],[]),("BPQ",["BPQ020","BPQ080"],[]),
        ("GHB",["LBXGH","WTPH2YR"],["WTPH2YR"] if s!="L" else []),
        ("TCHOL",["LBXTC"],[]),("WHQ",["WHD010","WHD020"],[])]:
        a=a.merge(read(directory,base,s,["SEQN"]+cols,optional),on="SEQN",how="left",validate="1:1")
    prefix="BPXO" if s=="L" else "BPX"
    sy=[f"{prefix}SY{i}" for i in range(1,4 if s=="L" else 5)]
    di=[f"{prefix}DI{i}" for i in range(1,4 if s=="L" else 5)]
    a=a.merge(read(directory,prefix,s,["SEQN"]+sy+di),on="SEQN",how="left",validate="1:1")
    sys,dia=a[sy].to_numpy(),a[di].to_numpy()
    valid=np.isfinite(sys)&np.isfinite(dia)&(sys>0)&(dia>=0)
    mask=valid.copy()
    # Use all available valid paired readings after discarding the first when >=2.
    multi=valid.sum(axis=1)>=2; first=np.argmax(valid,axis=1)
    mask[np.flatnonzero(multi),first[multi]]=False
    n=mask.sum(axis=1)
    a["SBP"]=np.divide(np.where(mask,sys,0).sum(axis=1),n,out=np.full(len(a),np.nan),where=n>0)
    a["DBP"]=np.divide(np.where(mask,dia,0).sum(axis=1),n,out=np.full(len(a),np.nan),where=n>0)
    a=a[(a.RIDAGEYR>=20)&(a.RIDEXPRG!=1)].copy()
    a["DMDEDUC2"]=a.DMDEDUC2.where(a.DMDEDUC2.between(1,5))
    a["HIQ011"]=a.HIQ011.where(a.HIQ011.isin([1,2]))
    return a
