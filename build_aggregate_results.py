"""Build tables and figures from reproduced aggregate scenario outputs.
Run: python build_verified_results.py --results /path/to/extracted/user/results --reference /path/to/reference_results --hashes /path/to/source_hashes_tested.json --out .
Requires numpy, pandas, matplotlib only. Never reads patient-level input files.
"""
import argparse,json,pathlib
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
P=pathlib.Path
parser=argparse.ArgumentParser()
parser.add_argument('--results',type=P,required=True)
parser.add_argument('--reference',type=P,required=True)
parser.add_argument('--hashes',type=P,required=True)
parser.add_argument('--out',type=P,default=P('.'))
a=parser.parse_args()
T=a.out/'tables';F=a.out/'figures';T.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
def save(d,n):
    d.to_csv(T/(n+'.csv'),index=False)
def load(f):return pd.read_csv(a.results/f)
names={'diabetes':'Diabetes readmission','support':'SUPPORT2','icu':'PhysioNet ICU','nhanes':'NHANES mortality'}
order=['diabetes','support','icu','nhanes']
short=['Diabetes','SUPPORT2','ICU','NHANES']
keys=[('label','train'),('unit','deployment'),('unit','both'),('linkage','deployment'),('missing','deployment')]
labs=['Label noise\n(training)','Unit mismatch\n(deployment)','Unit mismatch\n(both stages)','Record linkage\n(deployment)','Missingness\n(deployment)']
# File and manifest reproducibility.
manifest=json.loads((a.results/'source_manifest.json').read_text())
expected=json.loads(a.hashes.read_text())
expected_hashes={x['file']:x['sha256'] for x in expected};actual_hashes={x['file']:x['sha256'] for x in manifest['sources']}
assert actual_hashes==expected_hashes
meta=json.loads((a.results/'v6_calibrated/metadata.json').read_text());assert meta==json.loads((a.reference/'v6_calibrated/metadata.json').read_text())
audit=[]
for f in sorted(a.reference.rglob('*.csv')):
    path=f.relative_to(a.reference)
    if path.parts[0] == 'v6_followup': continue
    x=pd.read_csv(f);y=load(path)
    assert x.shape==y.shape and list(x)==list(y)
    max_abs=0.;n_cat=0;n_num=0
    for c in x:
        if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c]):
            delta=(x[c]-y[c]).abs()
            max_abs=max(max_abs,float(delta.max()))
            n_num+=int((delta>1e-8).sum())
        else:n_cat+=int((x[c].fillna('').astype(str)!=y[c].fillna('').astype(str)).sum())
    audit.append(dict(file=str(path),rows=len(y),columns=len(y.columns),missing_cells=int(y.isna().sum().sum()),largest_absolute_numeric_difference=max_abs,numeric_cells_not_matching_at_1e_8=n_num,categorical_differences=n_cat))
    assert n_cat==n_num==0
save(pd.DataFrame(audit),'Reproduction_Audit')
save(pd.DataFrame([dict(file=k,sha256=v,match=True) for k,v in sorted(actual_hashes.items())]),'Source_Hash_Audit')
# Cohort table, baseline.
c=[]
for ds in order:
    q=meta['dataset'][ds]['splits']
    c.append(dict(dataset=names[ds],total=sum(j['n'] for j in q),train_n=q[0]['n'],calibration_validation_n=q[1]['n'],test_n=q[2]['n'],train_events=q[0]['events'],validation_events=q[1]['events'],test_events=q[2]['events'],all_events=sum(j['events'] for j in q),test_event_fraction=q[2]['events']/q[2]['n']))
save(pd.DataFrame(c),'Table1_Cohorts')
s=load('v6_stage/dose_stage_metrics.csv')
baseline=s[s.stage=='reference'].copy()
save(baseline[['dataset','model','calibration','test_brier','test_auc','test_ap','calibration_gap','sensitivity','specificity']],'TableS1_Reference_Performance')
# Main repeated contrasts at 20%.
k=load('v6_matched/key_contrast_repeat_metrics.csv')
summ=k.groupby(['fault','stage','calibration']).agg(scenarios=('delta_brier','size'),mean_excess_brier=('delta_brier','mean'),mean_auc_change=('delta_auc','mean'),min_excess_brier=('delta_brier','min'),max_excess_brier=('delta_brier','max'),n_conditional_90pct_interval_above_zero=('boot_p05',lambda x:(x>0).sum()),n_conditional_90pct_interval_below_zero=('boot_p95',lambda x:(x<0).sum())).reset_index()
save(summ,'Table2_Repeated_Contrasts')
byds=k.groupby(['dataset','fault','stage','calibration']).agg(scenarios=('delta_brier','size'),mean_excess_brier=('delta_brier','mean'),mean_auc_change=('delta_auc','mean')).reset_index()
save(byds,'TableS2_Contrasts_by_Dataset')
# Full nominal dose stage curves. 
sd=s.merge(baseline[['dataset','model','calibration','test_brier','test_auc']].rename(columns={'test_brier':'reference_brier','test_auc':'reference_auc'}),on=['dataset','model','calibration'])
sd=sd[sd.stage!='reference'].assign(excess_brier=lambda x:x.test_brier-x.reference_brier,delta_auc=lambda x:x.test_auc-x.reference_auc)
save(sd.groupby(['fault','stage','rate','calibration']).agg(mean_excess_brier=('excess_brier','mean'),mean_auc_change=('delta_auc','mean'),n=('excess_brier','size')).reset_index(),'TableS3_Dose_Stage')
# Decision gate.
g=load('v6_gate/decision_gate.csv')
piv=g.pivot(index=['dataset','profile','rep','cost'],columns='policy',values=['spent','test_brier','test_auc'])
pols=['calibration_only','forced_repair','decision_gate','gate_partial_60']
gs=[]
for ds,v in [('all',piv)]+[(i,piv.loc[i]) for i in order]:
    for pol in pols:
        gain=v.test_brier.calibration_only-v.test_brier[pol]
        gs.append(dict(dataset=ds,policy=pol,scenarios=len(v),mean_cost=v.spent[pol].mean(),mean_test_brier=v.test_brier[pol].mean(),mean_brier_gain=gain.mean(),mean_auc_gain=(v.test_auc[pol]-v.test_auc.calibration_only).mean(),repairs_selected=int((v.spent[pol]>0).sum()),brier_improved=int((gain>1e-10).sum()),brier_worsened=int((gain< -1e-10).sum()),brier_tied=int((gain.abs()<=1e-10).sum())))
gs=pd.DataFrame(gs);save(gs,'Table3_Gate_and_Cost')
# rank and strategy summaries
rd=load('v6_calibrated/rank_instability.csv');rd=rd[rd.model=='shared'].copy()
rank=rd.groupby('calibration').apply(lambda q:pd.Series(dict(n=len(q),n_top_changed=int((q.isolated_top!=q.mixed_top).sum()),mean_kendall_tau=q.kendall_tau.mean())),include_groups=False).reset_index()
save(rank,'TableS4_Rank_Instability')
po=load('v6_calibrated/portfolio_decisions.csv')
po=po[po.model=='shared'];pw=po.pivot(index=['dataset','profile','rep','cost','calibration'],columns='policy',values='test_brier')
pr=[]
for mode,v in pw.groupby(level='calibration'):
    for b in ['prevalence','isolated_impact','conditional_single','conditional_greedy','random_maximal','full_validation']:
        diff=v[b]-v.pairwise;pr.append(dict(calibration=mode,comparison=b,scenarios=len(v),pairwise_wins=int((diff>1e-10).sum()),pairwise_losses=int((diff< -1e-10).sum()),ties=int((diff.abs()<=1e-10).sum()),mean_pairwise_brier_gain=diff.mean()))
save(pd.DataFrame(pr),'TableS5_Interaction_Selection')
# Observed source substitution.
t=load('v6_natural_mismatch/source_substitution_metrics.csv')
z=t[t.state==0][['dataset','model','stage','calibration','test_brier','test_auc']].rename(columns={'test_brier':'reference_brier','test_auc':'reference_auc'})
t=t.merge(z,on=['dataset','model','stage','calibration']).assign(excess_brier=lambda x:x.test_brier-x.reference_brier,delta_auc=lambda x:x.test_auc-x.reference_auc)
save(t,'TableS6_Observed_Source_Substitution')
# Matched age-exposure analysis.
m=load('v6_matched/matched_scenario_metrics.csv')
b=m[m.scenario=='reference'][['dataset','rep','model','group','calibration','brier','auc','sensitivity','specificity','gap']]
m=m.merge(b,on=['dataset','rep','model','group','calibration'],suffixes=('','_reference'))
m=m[m.scenario!='reference'].copy()
cols=['brier','auc','sensitivity','specificity','gap']
for col in cols:m['delta_'+col]=m[col]-m[col+'_reference']
save(m.groupby(['scenario','group','calibration'])[['delta_'+c for c in cols]].mean().reset_index(),'TableS7_Matched_Age_Scenarios')
save(m.groupby(['dataset','scenario','group','calibration'])[['delta_'+c for c in cols]].mean().reset_index(),'TableS8_Matched_Age_by_Dataset')
# Figures.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':12,'axes.titleweight':'bold','svg.fonttype':'none','savefig.facecolor':'white'})
raw='#C86C55';cal='#267E89';grey='#A5AEB3'
def out(fig,stem):
    fig.savefig(F/(stem+'.png'),dpi=300,bbox_inches='tight',pad_inches=.16)
    fig.savefig(F/(stem+'.svg'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
# F1: repeated contrasts, stage, independent calibration baseline.
fig,ax=plt.subplots(1,2,figsize=(11.2,4.9),layout='constrained',gridspec_kw={'width_ratios':[1.05,1]})
idx=np.arange(len(keys));off=.18
for mode,col,offx in [('raw',raw,-off),('recalibrated',cal,off)]:
    q=summ.set_index(['fault','stage','calibration'])
    vals=[q.loc[(*key,mode),'mean_excess_brier'] for key in keys];au=[100*q.loc[(*key,mode),'mean_auc_change'] for key in keys]
    ax[0].barh(idx+offx,vals,.32,color=col,label='Before recalibration' if mode=='raw' else 'After recalibration')
    ax[1].barh(idx+offx,au,.32,color=col)
for i in range(2):
    ax[i].set_yticks(idx,labs if i==0 else ['']*len(idx));ax[i].invert_yaxis();ax[i].axvline(0,color='0.25',lw=.8);ax[i].grid(axis='x',alpha=.2);ax[i].set_axisbelow(True)
ax[0].set_xlabel('Excess Brier score (positive = worse)');ax[1].set_xlabel('AUROC change (percentage points)')
ax[0].set_title('A  Probability prediction error',loc='left');ax[1].set_title('B  Discrimination',loc='left')
ax[0].legend(loc='lower right',frameon=False,fontsize=9)
out(fig,'Figure1_Stage_and_Calibration')
# F2: residual harm across cohorts
fig,ax=plt.subplots(1,2,figsize=(11.6,5.2),layout='constrained',gridspec_kw={'width_ratios':[1,1]})
q=byds[byds.calibration=='recalibrated'].set_index(['fault','stage','dataset'])
for i,(metric,title,scale,fmt) in enumerate([('mean_excess_brier','A  Excess Brier score',1000,'.2f'),('mean_auc_change','B  AUROC change (pp)',100,'.2f')]):
    data=np.array([[q.loc[(*key,d),metric]*scale for d in order] for key in keys])
    lim=np.abs(data).max();im=ax[i].imshow(data,cmap='RdBu_r' if i==0 else 'RdBu',vmin=-lim,vmax=lim,aspect='auto')
    for y in range(len(keys)):
      for x in range(len(order)):
        ax[i].text(x,y,format(data[y,x],fmt),ha='center',va='center',color='white' if abs(data[y,x])>.65*lim else '#222',fontsize=10)
    ax[i].set_xticks(range(len(order)),short,rotation=22,ha='right');ax[i].set_yticks(range(len(keys)),labs if i==0 else ['']*len(keys));ax[i].set_title(title+' (×10³)' if i==0 else title,loc='left')
    for spine in ax[i].spines.values():spine.set_visible(False)
    fig.colorbar(im,ax=ax[i],shrink=.68,pad=.02)
out(fig,'Figure2_Residual_Harm_by_Cohort')
# F3: policy tradeoff 
fig,ax=plt.subplots(1,2,figsize=(11.4,4.5),layout='constrained')
cat=['all']+order;labels=['All']+short;x=np.arange(5);q=gs.set_index(['dataset','policy'])
for i,(pol,color,lbl) in enumerate([('forced_repair',grey,'Forced repair'),('decision_gate',cal,'Decision gate'),('gate_partial_60','#D4A24C','Gate, 60% repair')]):
    dx=(i-1)*.25
    ax[0].bar(x+dx,[q.loc[(d,pol),'mean_cost'] for d in cat],.23,color=color,label=lbl)
    ax[1].bar(x+dx,[1000*q.loc[(d,pol),'mean_brier_gain'] for d in cat],.23,color=color)
for i in range(2):
    ax[i].set_xticks(x,labels,rotation=18,ha='right');ax[i].grid(axis='y',alpha=.2);ax[i].set_axisbelow(True);ax[i].axhline(0,color='0.3',lw=.7)
ax[0].set_ylabel('Mean hypothetical repair cost (units)');ax[1].set_ylabel('Mean Brier improvement (×10³)')
ax[0].set_title('A  Resource use',loc='left');ax[1].set_title('B  Held-out improvement vs recalibration',loc='left')
ax[0].legend(frameon=False,fontsize=9,loc='upper left',bbox_to_anchor=(0,-.22),ncol=3)
out(fig,'Figure3_Repair_Decision_Tradeoff')
print('Created',len(list(T.glob('*.csv'))),'tables and',len(list(F.glob('*'))),'figure files')
