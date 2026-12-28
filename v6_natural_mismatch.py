import numpy as np,pandas as pd
from pathlib import Path
from DQ_V6_Calibrated import nhanes,icu,fit,scores,SEED
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parent
def eval_sources(name,parts,meta,groups):
    features=meta['features'];rows=[]
    orig=[(x,y,w) for x,y,w,d in parts]
    fixed={kind:fit(*orig[0],kind) for kind in ('lr','hgb')}
    for state in range(1<<len(groups)):
        new=[]
        for x,y,w,d in parts:
            xx=x.copy()
            for j,(grp,cols) in enumerate(groups.items()):
                if state&(1<<j):
                    for ref,alt in cols:
                        xx[:,features.index(ref)]=d[alt].to_numpy(float)
            new.append((xx,y,w))
        for kind in ['lr','hgb']:
            for stage in ['deployment_only','consistent_retrain']:
                m=fixed[kind] if stage=='deployment_only' else fit(*new[0],kind)
                for cal,out in scores(m,*new[1],*new[2]).items():
                    rows.append(dict(dataset=name,state=state,model=kind,stage=stage,calibration=cal,alternate_sources='+'.join(k for j,k in enumerate(groups) if state&(1<<j)) or 'reference',**out))
    return rows
def restrict(parts,cols):
    result=[]
    for x,y,w,d in parts:
        keep=d[cols].notna().all(axis=1).to_numpy()
        result.append((x[keep],y[keep],w[keep]/w[keep].mean(),d.loc[keep].reset_index(drop=True)))
    return result
if __name__=='__main__':
    out=ROOT/'v6_natural_mismatch';out.mkdir(exist_ok=True)
    n,meta=nhanes()
    # use measured anthropometry, repeat BP summary, expanded phenotype in reference; all alternate counterparts must exist.
    # Replace physician history with expanded ascertainment in reference input, avoiding outcome leakage (target is later mortality).
    n2=[]
    for x,y,w,d in n:
        x=x.copy()
        for ref,alt in [('diab','diab_exp'),('htn','htn_exp'),('chol_hist','chol_exp')]:
            x[:,meta['features'].index(ref)]=d[alt].to_numpy()
        n2.append((x,y,w,d))
    gp={'reported_anthropometry':[('BMXWT','reported_kg'),('BMXHT','reported_cm')],
        'first_BP_reading':[('SBP','bp_first_s'),('DBP','bp_first_d')],
        'history_only_ascertainment':[('diab','diab'),('htn','htn'),('chol_hist','chol_hist')]}
    both=['BMXWT','BMXHT','reported_kg','reported_cm','SBP','DBP','bp_first_s','bp_first_d','diab','htn','chol_hist','diab_exp','htn_exp','chol_exp']
    n2=restrict(n2,both)
    print('NHANES',[(len(q[1]),int(q[1].sum())) for q in n2],flush=True)
    rows=eval_sources('nhanes',n2,meta,gp)
    p,meta=icu()
    gp={'early_vitals':[(k,k+'_early') for k in ('HR','Temp','RespRate','NISysABP','SysABP')],
        'early_metabolic':[(k,k+'_early') for k in ('Creatinine','BUN','Glucose','Na','HCO3')],
        'early_neuro_hematology':[(k,k+'_early') for k in ('GCS','WBC','Platelets','Urine')]}
    print('ICU',[(len(q[1]),int(q[1].sum())) for q in p],flush=True)
    rows+=eval_sources('icu',p,meta,gp)
    pd.DataFrame(rows).to_csv(out/'source_substitution_metrics.csv',index=False)
    print(pd.DataFrame(rows)[['dataset','alternate_sources','model','test_brier','test_auc']].to_string(index=False))
