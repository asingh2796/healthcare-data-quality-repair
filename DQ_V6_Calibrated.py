import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse, itertools, tarfile, hashlib, json
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,roc_auc_score,average_precision_score,roc_curve
from scipy.stats import kendalltau
from scipy.special import logit
import DQ_V5_NHANES_Verification as nh
ROOT=Path(__file__).resolve().parent
FAULTS=['label','missing','linkage','unit','coding','duplicate']
K=len(FAULTS); FULL=(1<<K)-1
RATES={'equal':(.12,)*6,'label_dominant':(.18,.08,.08,.08,.08,.08),'feature_dominant':(.04,.20,.18,.12,.12,.10)}
COSTS={'equal':(1,1,1,1,1,1),'label_link_expensive':(3,1,2,1,1,1),'missing_link_expensive':(1,3,2,1,1,1)}
SEED=20261221
def splitdf(d,seed):
    tr,rest=train_test_split(d,test_size=.4,stratify=d.y,random_state=seed)
    va,te=train_test_split(rest,test_size=.5,stratify=rest.y,random_state=seed+1)
    return [x.reset_index(drop=True) for x in (tr,va,te)]
def wrap(d,features,meta,split=None,alt=None):
    if split is None:split=splitdf(d,SEED)
    out=[]
    for p in split:
        x=p[features].to_numpy(float); y=p.y.to_numpy(int); w=p['w'].to_numpy(float) if 'w' in p else np.ones(len(p))
        out.append((x,y,w/w.mean(),p))
    meta=dict(meta,features=features)
    return out,meta
def diabetes():
    d=pd.read_csv(ROOT/'inputs/diabetic_data.csv',na_values='?',low_memory=False)
    d=d.loc[~d.discharge_disposition_id.isin([9,11,12,13,14,19,20,21,18,25,26])&d.readmitted.isin(['<30','>30','NO'])].copy()
    d=d.sample(frac=1,random_state=2718).drop_duplicates('patient_nbr')
    d['age_mid']=d.age.str.extract(r'\[(\d+)-')[0].astype(float)+5
    orig=['number_inpatient','number_emergency','number_outpatient','num_medications','num_lab_procedures','num_procedures','time_in_hospital','number_diagnoses','age_mid']
    d=d.dropna(subset=orig+['patient_nbr'])
    v3=d.sample(n=12000,random_state=2719).patient_nbr
    d=d.loc[~d.patient_nbr.isin(v3)]
    v4=d.sample(n=18000,random_state=91573).patient_nbr
    d=d.loc[~d.patient_nbr.isin(v4)].copy()
    d['med']=d.diabetesMed.map({'Yes':1,'No':0})
    d['sex']=d.gender.map({'Male':1,'Female':0})
    d['y']=d.readmitted.eq('<30').astype(int)
    d=d.sample(n=min(14000,len(d)),random_state=SEED)
    fs=orig+['med','sex']
    return wrap(d,fs,dict(age='age_mid',unit='time_in_hospital',scale=24.,offset=0.,code='med',link=['time_in_hospital','num_medications','number_inpatient'],missing=['time_in_hospital','num_lab_procedures','number_inpatient'],note='Excluded V3/V4 sampled patients; one encounter per patient; readmission <30d'))
def support():
    d=pd.read_csv(ROOT/'inputs/support2_uci.csv')
    d['y']=d.hospdead.astype(int); d['cancer']=d.ca.map({'no':0,'yes':1,'metastatic':1})
    fs=['age','meanbp','hrt','resp','temp','num.co','scoma','hday','diabetes','dementia','cancer']
    return wrap(d,fs,dict(age='age',unit='temp',scale=1.8,offset=32.,code='diabetes',link=['temp','meanbp','hrt'],missing=['temp','hrt','resp'],note='Previously explored SUPPORT2; assessment physiology, outcome in-hospital mortality'))
def icu_load():
    cached=ROOT/'physionet_features_v6.csv'
    if cached.exists():return pd.read_csv(cached)
    rows=[]
    vitals=['HR','Temp','RespRate','GCS','Creatinine','BUN','Glucose','Na','HCO3','WBC','Platelets','NISysABP','SysABP','Urine']
    for s in 'abc':
      outcomes=pd.read_csv(ROOT/'physionet_inputs'/f'Outcomes-{s}.txt')
      outcomes.columns=outcomes.columns.str.strip()
      labels=outcomes.set_index('RecordID')['In-hospital_death'].to_dict()
      with tarfile.open(ROOT/'physionet_inputs'/f'set-{s}.tar.gz','r:gz') as z:
       for member in z.getmembers():
        if not member.isfile() or not member.name.endswith('.txt'):continue
        f=z.extractfile(member); d=pd.read_csv(f);d['Value']=pd.to_numeric(d.Value,errors='coerce')
        t=d.Time.str.split(':',expand=True).astype(int); minutes=t[0]*60+t[1]
        rec=int(d.loc[d.Parameter=='RecordID','Value'].iloc[0])
        if rec not in labels:continue
        row={'id':rec,'set':s,'y':int(labels[rec])}
        for v in ['Age','Gender','ICUType']:
            vals=d.loc[(d.Parameter==v)&(d.Value>=0),'Value'];row[v]=vals.iloc[0] if len(vals) else np.nan
        for v in vitals:
            # no future features: first 24h. 0–12h alternate is separately stored.
            mask=(d.Parameter==v)&(d.Value>=0)&(minutes<=1440)
            a=d.loc[mask,'Value'];b=d.loc[mask&(minutes<=720),'Value']
            row[v]=a.median() if len(a) else np.nan; row[v+'_early']=b.median() if len(b) else np.nan
        rows.append(row)
    d=pd.DataFrame(rows);assert d.id.is_unique
    d.to_csv(cached,index=False);return d
def icu():
    d=icu_load();d=d[d.y.isin([0,1])].copy()
    # numeric binary gender is a distinct coded field; ICU type expanded.
    for k in (1,2,3,4):d['icu'+str(k)]=(d.ICUType==k).astype(float)
    fs=['Age','Gender','icu1','icu2','icu3','icu4','HR','Temp','RespRate','GCS','Creatinine','BUN','Glucose','Na','HCO3','WBC','Platelets','NISysABP','SysABP','Urine']
    return wrap(d,fs,dict(age='Age',unit='Temp',scale=1.8,offset=32.,code='Gender',link=['Temp','HR','GCS'],missing=['Temp','HR','Creatinine'],note='PhysioNet A/B/C distinct ICU stay records; 24h predictors; mortality; stays >=48h'),[d[d.set==s].reset_index(drop=True) for s in 'abc'])
def nhanes():
    rows=[]
    for year,s in [(2005,'D'),(2007,'E'),(2009,'F'),(2011,'G'),(2013,'H')]:
        a=nh.load_wave(ROOT/'nhanes_inputs',s)
        b=pd.read_sas(ROOT/'nhanes_inputs'/f'BMX_{s}.xpt',format='xport')[['SEQN','BMXWT','BMXHT']]
        a=a.merge(b,on='SEQN',how='left',validate='1:1')
        p=ROOT/'mortality_inputs'/f'NHANES_{year}_{year+1}_MORT_2019_PUBLIC.dat'
        m=pd.read_fwf(p,colspecs=[(0,6),(14,15),(15,16),(45,48)],names=['SEQN','elig','mort','months'],na_values='.')
        for c in m:m[c]=pd.to_numeric(m[c],errors='coerce')
        a=a.merge(m,on='SEQN',validate='1:1')
        a=a[(a.elig==1)&a.mort.isin([0,1])&a.months.notna()&((a.months>=60)|(a.mort==1))&a.WTMEC2YR.gt(0)].copy()
        a['y']=((a.mort==1)&(a.months<=60)).astype(int)
        a['year']=year;a['w']=a.WTMEC2YR
        a['diab']=a.DIQ010.map({1:1,2:0});a['htn']=a.BPQ020.map({1:1,2:0});a['chol_hist']=a.BPQ080.map({1:1,2:0})
        a['diab_exp']=np.where(a.diab.notna()&a.LBXGH.notna(),((a.diab==1)|(a.LBXGH>=6.5)).astype(float),np.nan)
        a['htn_exp']=np.where(a.htn.notna()&a.SBP.notna()&a.DBP.notna(),((a.htn==1)|(a.SBP>=140)|(a.DBP>=90)).astype(float),np.nan)
        a['chol_exp']=np.where(a.chol_hist.notna()&a.LBXTC.notna(),((a.chol_hist==1)|(a.LBXTC>=240)).astype(float),np.nan)
        a['reported_kg']=a.WHD020.where(a.WHD020.between(50,700))*.45359237
        a['reported_cm']=a.WHD010.where(a.WHD010.between(48,90))*2.54
        a['bp_first_s']=a.BPXSY1.where(a.BPXSY1>0);a['bp_first_d']=a.BPXDI1.where(a.BPXDI1>=0)
        rows.append(a)
    d=pd.concat(rows,ignore_index=True)
    fs=['RIDAGEYR','RIAGENDR','INDFMPIR','BMXWT','BMXHT','SBP','DBP','LBXGH','LBXTC','diab','htn','chol_hist']
    return wrap(d,fs,dict(age='RIDAGEYR',unit='BMXWT',scale=2.20462262,offset=0.,code='diab',link=['BMXWT','SBP','DBP'],missing=['BMXWT','SBP','LBXGH'],note='Survey examination weight; public-use 2019 linked mortality, exam follow-up may be perturbed; 60-month recorded death outcome'),[d[d.year<=2007].reset_index(drop=True),d[d.year==2009].reset_index(drop=True),d[d.year>=2011].reset_index(drop=True)])
def choose(r,valid,n,rate):
    candidates=np.flatnonzero(valid);m=min(len(candidates),round(n*rate))
    return r.choice(candidates,m,replace=False) if m else np.array([],int)
def masks(x,y,meta,rates,seed,train):
    r=np.random.default_rng(seed);n=len(y);fs=meta['features']
    link=[fs.index(v) for v in meta['link']];missing=[fs.index(v) for v in meta['missing']]
    u,c,age=[fs.index(meta[v]) for v in ['unit','code','age']]
    # Only observed members of blocks are masked; selected rows have at least one observed block value.
    idx=[choose(r,np.ones(n,bool),n,rates[0]) if train else np.array([],int),
         choose(r,np.isfinite(x[:,missing]).any(1),n,rates[1]),
         choose(r,np.isfinite(x[:,link]).any(1),n,rates[2]),
         choose(r,np.isfinite(x[:,u]),n,rates[3]),
         choose(r,np.isfinite(x[:,c])&np.isin(x[:,c],[0,1]),n,rates[4]),
         choose(r,np.ones(n,bool),n,rates[5]) if train else np.array([],int)]
    # within-age-band cyclic donor swaps; no singleton swaps; if missing age use separate band.
    aged=np.where(np.isfinite(x[:,age]),np.floor(x[:,age]/15),-1)
    li=idx[2];dest=[];donor=[]
    for group in np.unique(aged[li]):
        ids=li[aged[li]==group]
        if len(ids)>1:
            dest.extend(ids);donor.extend(np.roll(ids,1))
    idx[2]=np.array(dest,int); donor=np.array(donor,int)
    # Nested partial-resolution draws common across actions and repair bundles.
    draws=[r.random(len(a)) for a in idx]
    return idx,donor,draws
def apply(part,m,meta,state,fraction):
    x,y,w,_=part; xx=x.copy();yy=y.copy();ww=w.copy()
    idx,donor,draws=m; fs=meta['features']
    remain=[(draws[j]>=fraction) if state&(1<<j) else np.ones(len(idx[j]),bool) for j in range(K)]
    ids=[idx[j][remain[j]] for j in range(K)]
    j=[fs.index(v) for v in meta['link']];ms=[fs.index(v) for v in meta['missing']]
    u,c=fs.index(meta['unit']),fs.index(meta['code'])
    yy[ids[0]]=1-yy[ids[0]]
    # Replay original source pipelines: linkage before unit scaling before field omission.
    xx[np.ix_(ids[2],j)]=x[np.ix_(donor[remain[2]],j)]
    xx[ids[3],u]=meta['scale']*xx[ids[3],u]+meta['offset']
    xx[ids[4],c]=1-xx[ids[4],c]
    xx[np.ix_(ids[1],ms)]=np.nan
    if len(ids[5]):
        xx=np.vstack([xx,xx[ids[5]]]);yy=np.r_[yy,1-yy[ids[5]]];ww=np.r_[ww,ww[ids[5]]]
    return xx,yy,ww
def fit(x,y,w,kind):
    if kind=='lr':
        p=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=1,max_iter=400))
        p.fit(x,y,logisticregression__sample_weight=w)
    else:
        p=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=5,learning_rate=.08,early_stopping=False,random_state=SEED))
        p.fit(x,y,histgradientboostingclassifier__sample_weight=w)
    return p
def scores(model,xv,yv,wv,xt,yt,wt):
    pv=model.predict_proba(xv)[:,1];pt=model.predict_proba(xt)[:,1]
    # Trusted validation records are split disjointly for probability calibration and policy selection.
    ci,si=train_test_split(np.arange(len(yv)),test_size=.5,stratify=yv,random_state=SEED)
    z=lambda p:logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1)
    cal=LogisticRegression(C=1000,max_iter=500).fit(z(pv[ci]),yv[ci],sample_weight=wv[ci])
    variants={'raw':(pv[si],pt),'recalibrated':(cal.predict_proba(z(pv[si]))[:,1],cal.predict_proba(z(pt))[:,1])}
    out={}
    for k,(pval,ptest) in variants.items():
      fpr,tpr,th=roc_curve(yv[si],pval,sample_weight=wv[si]);valid=np.flatnonzero(fpr<=.2+1e-12)
      threshold=th[valid[np.argmax(tpr[valid])]];p=ptest>=threshold
      out[k]=dict(val_brier=brier_score_loss(yv[si],pval,sample_weight=wv[si]),test_brier=brier_score_loss(yt,ptest,sample_weight=wt),test_auc=roc_auc_score(yt,ptest,sample_weight=wt),test_ap=average_precision_score(yt,ptest,sample_weight=wt),calibration_gap=np.average(ptest-yt,weights=wt),sensitivity=np.average(p[yt==1],weights=wt[yt==1]),specificity=np.average(~p[yt==0],weights=wt[yt==0]))
    return out
def state_cost(state,c):return sum(c[j] for j in range(K) if state&(1<<j))
def feasible(c,cap):return [s for s in range(1<<K) if state_cost(s,c)<=cap]
def pick(values,ok,c):return max(ok,key=lambda a:(values[a],-state_cost(a,c),-a))
def choose_policy(val,counts,c,cap):
    ok=feasible(c,cap);one=np.array([val[0]-val[1<<j] for j in range(K)])
    isolated=np.array([val[FULL^(1<<j)]-val[FULL] for j in range(K)])
    pairs={(j,k):val[1<<j]+val[1<<k]-val[(1<<j)|(1<<k)]-val[0] for j in range(K) for k in range(j+1,K)}
    add=lambda arr:np.array([sum(arr[j] for j in range(K) if a&(1<<j)) for a in range(1<<K)])
    pair=add(one)+np.array([sum(v for (j,k),v in pairs.items() if a&(1<<j) and a&(1<<k)) for a in range(1<<K)])
    greedy=0
    while True:
        choices=[j for j in range(K) if not greedy&(1<<j) and (greedy|(1<<j)) in ok]
        if not choices:break
        best=max(choices,key=lambda j:((val[greedy]-val[greedy|(1<<j)])/c[j],-j))
        if val[greedy]-val[greedy|(1<<best)]<=0:break
        greedy|=1<<best
    return dict(prevalence=pick(add(counts),ok,c),isolated_impact=pick(add(isolated),ok,c),conditional_single=pick(add(one),ok,c),pairwise=pick(pair,ok,c),conditional_greedy=greedy,full_validation=pick(-val,ok,c)),one,isolated,pairs
def describe(state):return '+'.join(FAULTS[j] for j in range(K) if state&(1<<j)) or 'none'
def summarize(rows,counts,meta,cfg):
    df=pd.DataFrame(rows);dec=[];rank=[];ints=[]
    for (ds,profile,rep,fraction,calibration),g in df.groupby(['dataset','profile','rep','repair_fraction','calibration']):
      piv=g.pivot(index='state',columns='model',values=['val_brier','test_brier'])
      v=piv['val_brier'].mean(axis=1).to_numpy(); t=piv['test_brier'].mean(axis=1).to_numpy()
      freq=np.array(counts[(ds,profile,rep)])
      for cname,c in COSTS.items():
       cap=sum(c)//2;pol,one,isolated,pairs=choose_policy(v,freq,c,cap)
       ok=feasible(c,cap)
       pol['test_oracle']=pick(-t,ok,c)
       maximal=[s for s in ok if not any(s&(1<<j)==0 and (s|(1<<j)) in ok for j in range(K))]
       for model in ('lr','hgb','shared'):
        vv=piv['val_brier'][model].to_numpy() if model!='shared' else v
        tt=piv['test_brier'][model].to_numpy() if model!='shared' else t
        # Shared policy selected without test feedback, evaluated separately on both models.
        for name,s in pol.items():dec.append(dict(dataset=ds,profile=profile,rep=rep,repair_fraction=fraction,calibration=calibration,cost=cname,budget=cap,model=model,policy=name,portfolio=describe(s),state=s,spent=state_cost(s,c),test_brier=tt[s],val_brier=vv[s],dirty_brier=tt[0],reference_brier=tt[FULL]))
        dec.append(dict(dataset=ds,profile=profile,rep=rep,repair_fraction=fraction,calibration=calibration,cost=cname,budget=cap,model=model,policy='random_maximal',portfolio='mean of feasible maximal bundles',state=-1,spent=np.mean([state_cost(s,c) for s in maximal]),test_brier=tt[maximal].mean(),val_brier=vv[maximal].mean(),dirty_brier=tt[0],reference_brier=tt[FULL]))
       # Alternative switching model selected in validation on unrepaired data.
       dm=piv['val_brier'].loc[0].idxmin()
       s=pol['pairwise'];dec.append(dict(dataset=ds,profile=profile,rep=rep,repair_fraction=fraction,calibration=calibration,cost=cname,budget=cap,model='lr',policy='dirty_model_switch',portfolio=dm,state=0,spent=0,test_brier=piv['test_brier'].loc[0,dm],val_brier=piv['val_brier'].loc[0,dm],dirty_brier=piv['test_brier'].loc[0,'lr'],reference_brier=piv['test_brier'].loc[FULL,'lr']))
       if cname=='equal':
        for model in ('lr','hgb','shared'):
         tt=piv['test_brier'][model].to_numpy() if model!='shared' else t
         iso=np.array([tt[FULL^(1<<j)]-tt[FULL] for j in range(K)])
         marg=np.array([tt[0]-tt[1<<j] for j in range(K)])
         tau=kendalltau(iso,marg).statistic
         rank.append(dict(dataset=ds,profile=profile,rep=rep,repair_fraction=fraction,calibration=calibration,model=model,isolated_top=FAULTS[np.argmax(iso)],mixed_top=FAULTS[np.argmax(marg)],kendall_tau=tau,**{f'isolated_{FAULTS[j]}':iso[j] for j in range(K)},**{f'marginal_{FAULTS[j]}':marg[j] for j in range(K)}))
         for j,k in itertools.combinations(range(K),2):ints.append(dict(dataset=ds,profile=profile,rep=rep,repair_fraction=fraction,calibration=calibration,model=model,pair=FAULTS[j]+'+'+FAULTS[k],synergy=tt[1<<j]+tt[1<<k]-tt[(1<<j)|(1<<k)]-tt[0]))
    return pd.DataFrame(dec),pd.DataFrame(rank),pd.DataFrame(ints)
def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    loaders={'diabetes':diabetes,'support':support,'icu':icu,'nhanes':nhanes}
    rows=[];freqs={};metadata={}
    for di,ds in enumerate(args.datasets):
      parts,meta=loaders[ds]();metadata[ds]=dict(meta,splits=[dict(n=len(p[1]),events=int(p[1].sum())) for p in parts])
      print('DATA',ds,metadata[ds],flush=True)
      for pi,profile in enumerate(args.profiles):
       rates=RATES[profile]
       for rep in range(args.reps):
        mm=[masks(x,y,meta,rates,SEED+di*10000+pi*1000+rep*10+i,i==0) for i,(x,y,w,_) in enumerate(parts)]
        counts=np.array([sum(len(m[0][j]) for m in mm) for j in range(K)])
        freqs[ds,profile,rep]=counts.tolist()
        for fraction in args.repair:
         for state in range(1<<K):
          tr,va,te=[apply(p,m,meta,state,fraction) for p,m in zip(parts,mm)]
          for kind in ('lr','hgb'):
            model=fit(*tr,kind)
            sm=scores(model,*va,*te)
            for cal_mode,metrics in sm.items():
              rows.append(dict(dataset=ds,profile=profile,rep=rep,repair_fraction=fraction,calibration=cal_mode,state=state,portfolio=describe(state),model=kind,**metrics))
         print('DONE',ds,profile,rep,fraction,flush=True)
         pd.DataFrame(rows).to_csv(out/'state_metrics.csv',index=False)
         a,b,c=summarize(rows,freqs,metadata,args)
         a.to_csv(out/'portfolio_decisions.csv',index=False);b.to_csv(out/'rank_instability.csv',index=False);c.to_csv(out/'interaction_effects.csv',index=False)
         (out/'metadata.json').write_text(json.dumps(dict(dataset=metadata,profiles=RATES,costs=COSTS,config=vars(args),exposures=[dict(dataset=k[0],profile=k[1],rep=k[2],counts=v) for k,v in freqs.items()]),indent=2,default=str))
    print('COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',default=['diabetes','support','icu','nhanes'])
    p.add_argument('--profiles',nargs='+',default=list(RATES))
    p.add_argument('--repair',nargs='+',type=float,default=[1.])
    p.add_argument('--reps',type=int,default=2);p.add_argument('--output',default='v6_results')
    run(p.parse_args())
