"""Summarize V6 follow-up without selecting scenarios from test performance."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,default=Path('v6_followup'))
p.add_argument('--reference',type=Path,default=None,help='Optional user-reproduced V6 output directory (contains v6_gate and v6_matched).')
args=p.parse_args()
out=args.output
g=pd.read_csv(out/'fixed_model_gate.csv')
c=pd.read_csv(out/'heldout_calibration.csv')
r=pd.read_csv(out/'calibration_bins.csv')
assert len(g)==1152 and not g.duplicated(['dataset','model','profile','rep','cost','selection','policy']).any()
assert len(c)==384 and not c.duplicated(['dataset','model','rep','fault','stage','calibration']).any()
gkey=['dataset','model','profile','rep','cost','selection']
wide=g.pivot(index=gkey,columns='policy',values=['test_brier_gain','spent','test_auc']).reset_index()
wide.columns=['_'.join(x).strip('_') for x in wide.columns]
dec=g[g.policy=='decision_gate'][gkey+['gate_repair','candidate','decision_lcb']]
wide=wide.merge(dec,on=gkey,validate='1:1')
sums=[]
def summary(group, name):
    acc=group.gate_repair
    forced=group.test_brier_gain_forced_repair
    gate=group.test_brier_gain_decision_gate
    partial=group.test_brier_gain_gate_partial_60
    spent=group.spent_forced_repair.sum()
    return dict(selection=group.selection.iloc[0],group=name,n=len(group),accepted=int(acc.sum()),
          accepted_improve=int(((gate>1e-12)&acc).sum()),accepted_worsen=int(((gate< -1e-12)&acc).sum()),
          accepted_partial_improve=int(((partial>1e-12)&acc).sum()),
          forced_improve=int((forced>1e-12).sum()),forced_worsen=int((forced< -1e-12).sum()),
          mean_forced_gain=forced.mean(),mean_gate_gain=gate.mean(),mean_partial_gain=partial.mean(),
          mean_gate_auc_gain=(group.test_auc_decision_gate-group.test_auc_calibration_only).mean(),
          mean_forced_auc_gain=(group.test_auc_forced_repair-group.test_auc_calibration_only).mean(),
          forced_spend=int(spent),gate_spend=int(group.spent_decision_gate.sum()),
          cost_saved=1-group.spent_decision_gate.sum()/spent if spent else np.nan,
          gain_retained=gate.sum()/forced.sum() if forced.sum()>0 else np.nan)
for sel,gr in wide.groupby('selection'):
    sums.append(summary(gr,'all'))
    for col in ['model','dataset']:
        for k,v in gr.groupby(col): sums.append(summary(v,k))
    for (ds,k),v in gr.groupby(['dataset','model']): sums.append(summary(v,ds+'_'+k))
pd.DataFrame(sums).to_csv(out/'fixed_model_gate_summary.csv',index=False)
wide.to_csv(out/'fixed_model_decisions.csv',index=False)
keys=['dataset','model','fault','stage','calibration']
cal_summary=c.groupby(keys,as_index=False).agg(n_reps=('rep','count'),mean_brier=('brier','mean'),mean_auc=('auc','mean'),
       mean_delta_brier=('delta_brier','mean'),mean_delta_auc=('delta_auc','mean'),
       mean_calibration_in_large=('calibration_in_large','mean'),mean_abs_calibration_in_large=('calibration_in_large',lambda x:x.abs().mean()),
       mean_calibration_slope=('calibration_slope','mean'),median_calibration_slope=('calibration_slope','median'),
       mean_abs_gap=('mean_gap',lambda x:x.abs().mean()),mean_abs_slope_error=('calibration_slope',lambda x:(x-1).abs().mean()),
       min_validation_platt_slope=('validation_platt_slope','min'))
cal_summary.to_csv(out/'heldout_calibration_summary.csv',index=False)
c[(c.calibration_fit_status!='ok')|((c.calibration!='raw')&(c.validation_platt_slope<=0))].to_csv(out/'calibration_flags.csv',index=False)
if args.reference:
    og=pd.read_csv(args.reference/'v6_gate'/'decision_gate.csv')
    okey=['dataset','profile','rep','cost']
    old=og[og.policy=='decision_gate'][okey+['candidate','baseline_model','candidate_model']]
    n=g[(g.policy=='decision_gate')&(g.selection=='shared_bundle')][okey+['model','candidate']]
    chk=n.merge(old,on=okey,suffixes=('_new','_old'),validate='many_to_one')
    mc=pd.read_csv(args.reference/'v6_matched'/'key_contrast_repeat_metrics.csv')
    k=['dataset','model','rep','fault','stage','calibration']
    nc=c[(c.fault!='reference')&c.calibration.isin(['raw','recalibrated'])][k+['delta_brier','delta_auc']]
    cmp=mc.merge(nc,on=k,suffixes=('_old','_new'),validate='one_to_one')
    assert len(chk)==144 and len(cmp)==240
    result=dict(shared_candidate_matches=int((chk.candidate_new==chk.candidate_old).sum()),shared_candidate_total=len(chk),
                matched_rows=len(cmp),max_abs_brier_delta_difference=float((cmp.delta_brier_old-cmp.delta_brier_new).abs().max()),
                max_abs_auc_delta_difference=float((cmp.delta_auc_old-cmp.delta_auc_new).abs().max()))
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    assert result['shared_candidate_matches']==144
    assert result['max_abs_brier_delta_difference']<1e-8 and result['max_abs_auc_delta_difference']<1e-8
# Calibration plot fixed selection: seed 0. Individual bin data also provided for all seeds.
for fault,stage in [('label','train'),('unit','deployment')]:
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for i,k in enumerate(['lr','hgb']):
        for j,ds in enumerate(['diabetes','support','icu','nhanes']):
            ax=axes[i,j]
            sub=r[(r.dataset==ds)&(r.model==k)]
            specs=[('reference','none',-1,'raw','Reference raw','#6b7280','--'),
                   ('reference','none',-1,'recalibrated','Reference recalibrated','#6b7280','-'),
                   (fault,stage,0,'raw','Fault raw','#b45309','--'),
                   (fault,stage,0,'recalibrated','Fault recalibrated','#007c83','-')]
            lim=.1
            for f,st,rep,cal,label,color,ls in specs:
                h=sub[(sub.fault==f)&(sub.stage==st)&(sub.rep==rep)&(sub.calibration==cal)].sort_values('predicted')
                ax.plot(h.predicted,h.observed,label=label,color=color,ls=ls,marker='o',markersize=3,linewidth=1.4)
                lim=max(lim,h.predicted.max(),h.observed.max())
            lim=min(1,max(.1,np.ceil((lim+.015)*10)/10))
            ax.plot([0,lim],[0,lim],color='#b0b0b0',ls=':',lw=1)
            ax.set(xlim=(0,lim),ylim=(0,lim),aspect='equal',title=f'{ds.upper() if ds in ["icu","nhanes"] else ds.title()} · {k.upper()}')
            if j==0:ax.set_ylabel('Observed event rate')
            if i==1:ax.set_xlabel('Mean predicted risk')
            ax.grid(alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.suptitle(f'Illustrative held-out calibration: {fault} fault ({stage}, 20% exposure)\nReplicate 0; panel-specific axes; weighted bins, no confidence intervals',fontsize=13)
    fig.savefig(out/f'calibration_{fault}_{stage}.png',dpi=220)
    plt.close(fig)
print(pd.DataFrame(sums).query("group in ['all','lr','hgb']").to_string(index=False))
