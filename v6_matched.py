from DQ_V6_Calibrated import *
from v6_gate import lower
from scipy.special import logit
from sklearn.model_selection import train_test_split
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def predictions(tr,va,te,kind,ci,model=None):
    m=fit(*tr,kind) if model is None else model
    pv=m.predict_proba(va[0])[:,1];pt=m.predict_proba(te[0])[:,1]
    z=lambda p:logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1)
    cal=LogisticRegression(C=1000,max_iter=500).fit(z(pv[ci]),va[1][ci],sample_weight=va[2][ci])
    return {'raw':pv,'recalibrated':cal.predict_proba(z(pv))[:,1]},{'raw':pt,'recalibrated':cal.predict_proba(z(pt))[:,1]}
def metrics(pv,pt,partv,partt,si,meta):
    yt,wt=partt[1:3];yv,wv=partv[1:3];age=partt[0][:,meta['features'].index(meta['age'])]
    fpr,tpr,th=roc_curve(yv[si],pv[si],sample_weight=wv[si]);valid=np.flatnonzero(fpr<=.2+1e-12)
    threshold=th[valid[np.argmax(tpr[valid])]]
    for grp,keep in [('all',np.ones(len(yt),bool)),('under65',age<65),('65plus',age>=65)]:
      if len(np.unique(yt[keep]))<2:continue
      y,w,p=yt[keep],wt[keep],pt[keep]
      yield dict(group=grp,n=len(y),events=int(y.sum()),brier=np.average((p-y)**2,weights=w),auc=roc_auc_score(y,p,sample_weight=w),gap=np.average(p-y,weights=w),sensitivity=np.average((p>=threshold)[y==1],weights=w[y==1]),specificity=np.average((p<threshold)[y==0],weights=w[y==0]))
def simulate(part,meta,scenario,seed,train):
    x,y,w,_=part; xx=x.copy(); yy=y.copy()
    age=x[:,meta['features'].index(meta['age'])];old=age>=65
    rng=np.random.default_rng(seed)
    if scenario=='reference':return (xx,yy,w),0,0,0
    biased=scenario.endswith('older');weights=np.where(old,3.,1.) if biased else np.ones(len(y))
    if scenario.startswith('label'):
        if not train:return (xx,yy,w),0,0,0
        eligible=np.flatnonzero(y==1);n=round(.3*len(eligible));ix=rng.choice(eligible,n,replace=False,p=weights[eligible]/weights[eligible].sum());yy[ix]=0
    else:
        if train:return (xx,yy,w),0,0,0
        cols=[meta['features'].index(j) for j in meta['missing']]
        eligible=np.flatnonzero(np.isfinite(x[:,cols]).all(axis=1));n=min(round(.1*len(y)),len(eligible));ix=rng.choice(eligible,n,replace=False,p=weights[eligible]/weights[eligible].sum());xx[np.ix_(ix,cols)]=np.nan
    return (xx,yy,w),len(ix),int(old[ix].sum()),int(old[eligible].sum())
def main():
 out=ROOT/'v6_matched';out.mkdir(exist_ok=True);rows=[];exposure=[];keyrows=[]
 for di,(ds,loader) in enumerate([('diabetes',diabetes),('support',support),('icu',icu),('nhanes',nhanes)]):
    parts,meta=loader();yv,wv=parts[1][1:3];yt,wt=parts[2][1:3]
    ci,si=train_test_split(np.arange(len(yv)),test_size=.5,stratify=yv,random_state=SEED)
    original=[(x,y,w) for x,y,w,d in parts]
    for kind in ['lr','hgb']:
        m0=fit(*original[0],kind)
        bpv,bpt=predictions(*original,kind,ci,m0)
        for rep in range(3):
            for scenario in ['reference','label_uniform','label_older','missing_uniform','missing_older']:
                changed=[simulate(part,meta,scenario,SEED+di*10000+rep*100+i,i==0) for i,part in enumerate(parts)]
                if kind=='lr':
                    for i,(_,n,old,oldeligible) in enumerate(changed):
                        exposure.append(dict(dataset=ds,rep=rep,scenario=scenario,partition=i,affected=n,affected_older=old,eligible_older=oldeligible))
                pv,pt=predictions(*(c[0] for c in changed),kind,ci,m0 if scenario.startswith('missing') or scenario=='reference' else None)
                for cal in pv:
                    for met in metrics(pv[cal],pt[cal],parts[1],parts[2],si,meta):
                        rows.append(dict(dataset=ds,model=kind,rep=rep,scenario=scenario,calibration=cal,**met))
        # Three fresh replications at the strongest prespecified stage contrasts.
        for rep in range(3):
            for fault,stage in [('label','train'),('unit','deployment'),('unit','both'),('linkage','deployment'),('missing','deployment')]:
                j=FAULTS.index(fault);rate=[0.]*K;rate[j]=.2
                mm=[masks(x,y,meta,rate,SEED+di*10000+rep*100+j*10+i+321,i==0) for i,(x,y,w,_) in enumerate(parts)]
                tr,va,te=[apply(p,mm[i],meta,FULL^(1<<j),1.) if (stage=='both' or (stage=='train' and i==0) or (stage=='deployment' and i>0)) else original[i] for i,p in enumerate(parts)]
                pv,pt=predictions(tr,va,te,kind,ci,m0 if stage=='deployment' else None)
                for cal in pt:
                    delta=(pt[cal]-yt)**2-(bpt[cal]-yt)**2
                    lcb=lower(delta,wt,parts[2][3],ds,SEED+77+rep)
                    ucb=-lower(-delta,wt,parts[2][3],ds,SEED+77+rep)
                    keyrows.append(dict(dataset=ds,model=kind,rep=rep,fault=fault,stage=stage,calibration=cal,delta_brier=np.average(delta,weights=wt),boot_p05=lcb,boot_p95=ucb,delta_auc=roc_auc_score(yt,pt[cal],sample_weight=wt)-roc_auc_score(yt,bpt[cal],sample_weight=wt)))
    print(ds,'done',flush=True)
    pd.DataFrame(rows).to_csv(out/'matched_scenario_metrics.csv',index=False)
    pd.DataFrame(exposure).to_csv(out/'matched_exposure.csv',index=False)
    pd.DataFrame(keyrows).to_csv(out/'key_contrast_repeat_metrics.csv',index=False)
if __name__=='__main__':main()
