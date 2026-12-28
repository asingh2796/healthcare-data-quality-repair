from DQ_V6_Calibrated import *
from pathlib import Path
from scipy.special import logit
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parent
def indices(y):
    ca,rest=train_test_split(np.arange(len(y)),test_size=2/3,stratify=y,random_state=SEED+33)
    sel,gate=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=SEED+34)
    return ca,sel,gate
def estimate(tr,va,te,kind,ca):
    m=fit(*tr,kind)
    pv=m.predict_proba(va[0])[:,1];pt=m.predict_proba(te[0])[:,1]
    z=lambda p:logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1)
    cal=LogisticRegression(C=1000,max_iter=500).fit(z(pv[ca]),va[1][ca],sample_weight=va[2][ca])
    return cal.predict_proba(z(pv))[:,1],cal.predict_proba(z(pt))[:,1]
def brier(y,p,w):return np.average((p-y)**2,weights=w)
def lower(diff,w,frame,ds,seed):
    rng=np.random.default_rng(seed); vals=[]
    if ds=='nhanes':
        groups=frame.groupby(['year','SDMVSTRA'],dropna=False).indices
        psu=[]
        for g in groups.values():
            sub=frame.iloc[g]; psu.append([np.asarray(g)[np.asarray(i)] for i in sub.groupby('SDMVPSU',dropna=False).indices.values()])
        for _ in range(1000):
            ix=np.concatenate([np.concatenate([p[i] for i in rng.integers(0,len(p),len(p))]) for p in psu])
            vals.append(np.average(diff[ix],weights=w[ix]))
    else:
        for _ in range(1000):
            ix=rng.integers(0,len(diff),len(diff));vals.append(np.average(diff[ix],weights=w[ix]))
    return float(np.quantile(vals,.05))
def main():
 out=ROOT/'v6_gate';out.mkdir(exist_ok=True);rows=[]
 for di,(ds,loader) in enumerate([('diabetes',diabetes),('support',support),('icu',icu),('nhanes',nhanes)]):
    parts,meta=loader();yv,wv=parts[1][1:3];yt,wt=parts[2][1:3]
    ca,sel,gate=indices(yv)
    for pi,(profile,rates) in enumerate(RATES.items()):
      for rep in (2,3):
        mm=[masks(x,y,meta,rates,SEED+di*10000+pi*1000+rep*10+i,i==0) for i,(x,y,w,_) in enumerate(parts)]
        cache={}
        def evaluate(state,kind,fraction=1.):
            key=(state,kind,fraction)
            if key not in cache:
                tr,va,te=[apply(p,m,meta,state,fraction) for p,m in zip(parts,mm)]
                cache[key]=estimate(tr,va,te,kind,ca)
            return cache[key]
        def val(state,k):
            return brier(yv[sel],evaluate(state,k)[0][sel],wv[sel])
        model_kinds=['lr','hgb']
        dkind=min(model_kinds,key=lambda k:val(0,k))
        dpv,dpt=evaluate(0,dkind)
        gain=[np.mean([val(0,k)-val(1<<j,k) for k in model_kinds]) for j in range(K)]
        for cname,c in COSTS.items():
            cap=sum(c)//2;ok=feasible(c,cap)
            vals=[sum(gain[j] for j in range(K) if a&(1<<j)) for a in range(1<<K)]
            s=pick(vals,ok,c);rkind=min(model_kinds,key=lambda k:val(s,k))
            rpv,rpt=evaluate(s,rkind)
            diff=(dpv[gate]-yv[gate])**2-(rpv[gate]-yv[gate])**2
            lcb=lower(diff,wv[gate],parts[1][3].iloc[gate].reset_index(drop=True),ds,SEED+di*100+pi*10+rep)
            repair=bool(s and lcb>0)
            base=dict(dataset=ds,profile=profile,rep=rep,cost=cname,budget=cap,candidate=describe(s),candidate_model=rkind,baseline_model=dkind,decision_gain=np.average(diff,weights=wv[gate]),decision_lcb=lcb,gate_repair=repair,gate_n=len(gate))
            variants={'calibration_only':(dpt,0),'forced_repair':(rpt,state_cost(s,c)),'decision_gate':(rpt if repair else dpt,state_cost(s,c) if repair else 0)}
            if repair:
                _,partial=evaluate(s,rkind,.60)
                variants['gate_partial_60']=(partial,state_cost(s,c))
            else:variants['gate_partial_60']=(dpt,0)
            for name,(pt,spent) in variants.items():
                rows.append(dict(base,policy=name,spent=spent,test_brier=brier(yt,pt,wt),test_auc=roc_auc_score(yt,pt,sample_weight=wt),test_ap=average_precision_score(yt,pt,sample_weight=wt),calibration_gap=np.average(pt-yt,weights=wt)))
      print(ds,profile,'done',flush=True)
      pd.DataFrame(rows).to_csv(out/'decision_gate.csv',index=False)
if __name__=='__main__':main()
