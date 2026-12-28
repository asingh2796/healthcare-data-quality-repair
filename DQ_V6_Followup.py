#!/usr/bin/env python3
"""V6 fixed-model gate and calibration audit; see PROTOCOL.md."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, sys
from pathlib import Path
def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v6-dir',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--output',type=Path,default=Path('v6_followup'))
    p.add_argument('--only',choices=['all','gate','calibration'],default='all')
    return p.parse_args()
args=parse()
sys.path.insert(0,str(args.v6_dir.resolve()))
from DQ_V6_Calibrated import *
import v6_gate as vg
from scipy.special import expit
from scipy.optimize import brentq, minimize
OUT=args.output.resolve(); OUT.mkdir(parents=True,exist_ok=True)
LOADERS=[('diabetes',diabetes),('support',support),('icu',icu),('nhanes',nhanes)]
KINDS=['lr','hgb']
def brier(y,p,w): return np.average((p-y)**2,weights=w)
def choose_bundle(gain,c,cap):
    vals=[sum(gain[j] for j in range(K) if a&(1<<j)) for a in range(1<<K)]
    return pick(vals,feasible(c,cap),c)
def gate_run():
    rows=[]
    for di,(ds,loader) in enumerate(LOADERS):
        parts,meta=loader(); yv,wv=parts[1][1:3]; yt,wt=parts[2][1:3]
        ca,sel,gate=vg.indices(yv)
        for pi,(profile,rates) in enumerate(RATES.items()):
            for rep in (2,3):
                mm=[masks(x,y,meta,rates,SEED+di*10000+pi*1000+rep*10+i,i==0) for i,(x,y,w,_) in enumerate(parts)]
                cache={}; decisions={}
                def evaluate(s,k,fraction=1.):
                    key=(s,k,fraction)
                    if key not in cache:
                        cache[key]=vg.estimate(*[apply(p,m,meta,s,fraction) for p,m in zip(parts,mm)],k,ca)
                    return cache[key]
                def val(s,k):
                    return brier(yv[sel],evaluate(s,k)[0][sel],wv[sel])
                gains={k:np.array([val(0,k)-val(1<<j,k) for j in range(K)]) for k in KINDS}
                shared=np.mean(list(gains.values()),axis=0)
                def decision(s,k):
                    key=(s,k)
                    if key not in decisions:
                        dpv,_=evaluate(0,k)
                        rpv,_=evaluate(s,k)
                        diff=(dpv[gate]-yv[gate])**2-(rpv[gate]-yv[gate])**2
                        lcb=vg.lower(diff,wv[gate],parts[1][3].iloc[gate].reset_index(drop=True),ds,SEED+di*100+pi*10+rep) if s else 0.
                        decisions[key]=(np.average(diff,weights=wv[gate]),lcb,bool(s and lcb>0))
                    return decisions[key]
                for cname,c in COSTS.items():
                    cap=sum(c)//2
                    for k in KINDS:
                        _,base=evaluate(0,k)
                        for strategy,gain in [('shared_bundle',shared),('within_model_bundle',gains[k])]:
                            s=choose_bundle(gain,c,cap)
                            _,repaired=evaluate(s,k)
                            dg,lcb,accept=decision(s,k)
                            partial=evaluate(s,k,.60)[1] if accept else base
                            variants={'calibration_only':(base,0),'forced_repair':(repaired,state_cost(s,c)),
                                      'decision_gate':(repaired if accept else base,state_cost(s,c) if accept else 0),
                                      'gate_partial_60':(partial,state_cost(s,c) if accept else 0)}
                            for policy,(pt,spent) in variants.items():
                                rows.append(dict(dataset=ds,profile=profile,rep=rep,cost=cname,budget=cap,model=k,
                                  selection=strategy,candidate=describe(s),candidate_state=s,decision_gain=dg,decision_lcb=lcb,
                                  gate_repair=accept,gate_n=len(gate),policy=policy,spent=spent,
                                  test_brier=brier(yt,pt,wt),test_auc=roc_auc_score(yt,pt,sample_weight=wt),
                                  test_ap=average_precision_score(yt,pt,sample_weight=wt),
                                  calibration_gap=np.average(pt-yt,weights=wt),test_brier_gain=brier(yt,base,wt)-brier(yt,pt,wt)))
            pd.DataFrame(rows).to_csv(OUT/'fixed_model_gate.csv',index=False)
            print('gate',ds,profile,'complete',flush=True)
def z(p):return logit(np.clip(p,1e-6,1-1e-6))
def offset_intercept(x,y,w):
    w=w/w.sum()
    return brentq(lambda a:np.dot(w,expit(a+x)-y),-100,100,xtol=1e-12)
def calibration_metrics(y,p,w):
    w=w/w.sum(); x=z(p); mu=np.dot(w,x); scale=np.sqrt(np.dot(w,(x-mu)**2))
    a=offset_intercept(x,y,w)
    joint_a=joint_b=np.nan
    status='constant_prediction'
    if scale>1e-10:
        u=(x-mu)/scale
        def loss(t):
            zz=t[0]+t[1]*u
            er=expit(zz)-y
            return np.dot(w,np.logaddexp(0,zz)-y*zz),np.array([np.dot(w,er),np.dot(w,er*u)])
        r=minimize(loss,[logit(np.dot(w,y)),0.],jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':500})
        joint_b=r.x[1]/scale; joint_a=r.x[0]-mu*joint_b
        status='ok' if (r.success or np.max(np.abs(r.jac))<1e-7) else 'nonconverged'
        zz=r.x[0]+r.x[1]*u
        if np.max(np.abs(r.x))>50 or np.max(np.abs(zz))>100: status='extreme_fit_inspect'
    return dict(n=len(y),events=int(y.sum()),observed_rate=np.dot(w,y),predicted_rate=np.dot(w,p),
                mean_gap=np.dot(w,p-y),brier=brier(y,p,w),auc=roc_auc_score(y,p,sample_weight=w),
                auc_after_logit_clipping=roc_auc_score(y,np.clip(p,1e-6,1-1e-6),sample_weight=w),
                clipped_low=int((p<1e-6).sum()),clipped_high=int((p>1-1e-6).sum()),
                calibration_in_large=a,joint_intercept=joint_a,calibration_slope=joint_b,calibration_fit_status=status,
                logit_sd=scale)
def prediction_variants(tr,va,te,k,ci,model=None):
    model=fit(*tr,k) if model is None else model
    pv=model.predict_proba(va[0])[:,1];pt=model.predict_proba(te[0])[:,1]
    cal=LogisticRegression(C=1000,max_iter=500).fit(z(pv[ci]).reshape(-1,1),va[1][ci],sample_weight=va[2][ci])
    a=float(cal.intercept_[0]); b=float(cal.coef_[0,0])
    pa,pb=a,b
    if b<=0:
        pb=1e-6;pa=offset_intercept(pb*z(pv[ci]),va[1][ci],va[2][ci])
    return {'raw':(pt,0.,1.),'recalibrated':(cal.predict_proba(z(pt).reshape(-1,1))[:,1],a,b),
            'positive_slope_sensitivity':(expit(pa+pb*z(pt)),pa,pb)}
def reliability(y,p,w):
    edges=np.unique(np.quantile(p,np.linspace(0,1,11)))
    bins=np.searchsorted(edges[1:-1],p,side='right')
    for i in np.unique(bins):
        ix=bins==i
        yield dict(bin=int(i)+1,n=int(ix.sum()),events=int(y[ix].sum()),weight_sum=w[ix].sum(),
                   predicted=np.average(p[ix],weights=w[ix]),observed=np.average(y[ix],weights=w[ix]),
                   p_min=p[ix].min(),p_max=p[ix].max())
def calibration_run():
    rows=[]; bins=[]
    for di,(ds,loader) in enumerate(LOADERS):
        parts,meta=loader();yv,wv=parts[1][1:3]; yt,wt=parts[2][1:3]
        ci,si=train_test_split(np.arange(len(yv)),test_size=.5,stratify=yv,random_state=SEED)
        original=[(x,y,w) for x,y,w,d in parts]
        for k in KINDS:
            model=fit(*original[0],k)
            base=prediction_variants(*original,k,ci,model)
            bm={a:calibration_metrics(yt,x[0],wt) for a,x in base.items()}
            def record(fault,stage,rep,variants):
                for cal,(p,a,b) in variants.items():
                    key=dict(dataset=ds,model=k,rep=rep,fault=fault,stage=stage,calibration=cal)
                    met=calibration_metrics(yt,p,wt)
                    rows.append(dict(key,validation_platt_intercept=a,validation_platt_slope=b,**met,
                                     delta_brier=met['brier']-bm[cal]['brier'],delta_auc=met['auc']-bm[cal]['auc']))
                    for r in reliability(yt,p,wt):bins.append(dict(key,**r))
            record('reference','none',-1,base)
            for rep in range(3):
                for fault,stage in [('label','train'),('unit','deployment'),('unit','both'),('linkage','deployment'),('missing','deployment')]:
                    j=FAULTS.index(fault);rate=[0.]*K;rate[j]=.2
                    mm=[masks(x,y,meta,rate,SEED+di*10000+rep*100+j*10+i+321,i==0) for i,(x,y,w,_) in enumerate(parts)]
                    tr,va,te=[apply(p,mm[i],meta,FULL^(1<<j),1.) if (stage=='both' or (stage=='train' and i==0) or (stage=='deployment' and i>0)) else original[i] for i,p in enumerate(parts)]
                    record(fault,stage,rep,prediction_variants(tr,va,te,k,ci,model if stage=='deployment' else None))
        pd.DataFrame(rows).to_csv(OUT/'heldout_calibration.csv',index=False)
        pd.DataFrame(bins).to_csv(OUT/'calibration_bins.csv',index=False)
        print('calibration',ds,'complete',flush=True)
if __name__=='__main__':
    if args.only in ('all','gate'): gate_run()
    if args.only in ('all','calibration'): calibration_run()
