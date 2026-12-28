import pandas as pd,numpy as np
from pathlib import Path
from DQ_V6_Calibrated import diabetes,support,icu,nhanes,masks,apply,fit,scores,FAULTS,FULL,SEED
ROOT=Path(__file__).resolve().parent
def main():
    rows=[];out=ROOT/'v6_stage';out.mkdir(exist_ok=True)
    for di,(ds,loader) in enumerate([('diabetes',diabetes),('support',support),('icu',icu),('nhanes',nhanes)]):
        parts,meta=loader()
        for kind in ('lr','hgb'):
            original=[(x,y,w) for x,y,w,_ in parts]
            m0=fit(*original[0],kind)
            base=scores(m0,*original[1],*original[2])
            for mode,metrics in base.items():rows.append(dict(dataset=ds,model=kind,stage='reference',fault='none',rate=0,calibration=mode,**metrics))
            for j,fault in enumerate(FAULTS+['numeric_noise']):
                stages=['train'] if fault in ('label','duplicate') else ['train','deployment','both']
                for rate in (.02,.05,.10,.20):
                    rates=[0.]*6
                    if j<6:rates[j]=rate
                    mm=[masks(x,y,meta,rates,SEED+di*10000+j*1000+i,i==0) for i,(x,y,w,_) in enumerate(parts)]
                    for stage in stages:
                        transformed=[]
                        for i,(part,m) in enumerate(zip(parts,mm)):
                            active=(stage=='both' or stage=='train' and i==0 or stage=='deployment' and i>0)
                            if not active: transformed.append(original[i]); continue
                            if j<6:transformed.append(apply(part,m,meta,FULL^(1<<j),1.))
                            else:
                                x,y,w=original[i];xx=x.copy();u=meta['features'].index(meta['unit'])
                                r=np.random.default_rng(SEED+di*10000+i)
                                candidates=np.flatnonzero(np.isfinite(x[:,u]));idx=r.permutation(candidates)[:round(rate*len(x))]
                                noise=r.normal(0,np.nanstd(original[0][0][:,u]),len(idx))
                                xx[idx,u]+=noise;transformed.append((xx,y,w))
                        m=m0 if stage=='deployment' else fit(*transformed[0],kind)
                        for cal,metrics in scores(m,*transformed[1],*transformed[2]).items():
                            rows.append(dict(dataset=ds,model=kind,stage=stage,fault=fault,rate=rate,calibration=cal,**metrics))
            pd.DataFrame(rows).to_csv(out/'dose_stage_metrics.csv',index=False);print(ds,kind,'done',flush=True)
if __name__=='__main__':main()
