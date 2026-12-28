from pathlib import Path
import tarfile,pandas as pd,numpy as np
from collections import defaultdict
R=Path(__file__).resolve().parent
vitals=['HR','Temp','RespRate','GCS','Creatinine','BUN','Glucose','Na','HCO3','WBC','Platelets','NISysABP','SysABP','Urine'];wanted=set(vitals)
rows=[]
for s in 'abc':
 labels=pd.read_csv(R/'physionet_inputs'/f'Outcomes-{s}.txt').set_index('RecordID')['In-hospital_death'].to_dict()
 with tarfile.open(R/'physionet_inputs'/f'set-{s}.tar.gz','r:gz') as z:
  for m in z:
   if not m.isfile() or not m.name.endswith('.txt'):continue
   v=defaultdict(list);early=defaultdict(list);static={}
   f=z.extractfile(m);next(f)
   for line in f:
    ss=line.strip().decode().split(',')
    if len(ss)!=3:continue
    time,param,value=ss
    if param not in wanted and param not in ['Age','Gender','ICUType','RecordID']:continue
    try:val=float(value)
    except ValueError:continue
    if not np.isfinite(val) or val<0:continue
    if param not in wanted:
     static.setdefault(param,val);continue
    h,mins=map(int,time.split(':'));mins+=60*h
    if mins<=1440:
     v[param].append(val)
     if mins<=720:early[param].append(val)
   rid=int(static['RecordID'])
   if rid not in labels:continue
   row={'id':rid,'set':s,'y':int(labels[rid])}
   row.update({k:static.get(k,np.nan) for k in ('Age','Gender','ICUType')})
   for k in vitals:
    row[k]=np.median(v[k]) if v[k] else np.nan
    row[k+'_early']=np.median(early[k]) if early[k] else np.nan
   rows.append(row)
 print(s,len(rows),flush=True)
d=pd.DataFrame(rows);assert d.id.is_unique
d.to_csv(R/'physionet_features_v6.tmp',index=False)
(R/'physionet_features_v6.tmp').replace(R/'physionet_features_v6.csv')
print('created',len(d))
