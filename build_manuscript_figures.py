from pathlib import Path
import argparse,shutil,pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
parser=argparse.ArgumentParser(description="Rebuild all figures used in the manuscript and supplement.")
parser.add_argument('--results',type=Path,required=True)
parser.add_argument('--aggregate',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
a=parser.parse_args()
out=a.out;out.mkdir(parents=True,exist_ok=True)
g=pd.read_csv(a.results/'v6_followup'/'fixed_model_gate.csv')
for src,dst in [('Figure1_Stage_and_Calibration.png','Figure2_Stage_and_Calibration.png'),('Figure2_Residual_Harm_by_Cohort.png','Figure3_Residual_Harm_by_Cohort.png')]:
    shutil.copyfile(a.aggregate/src,out/dst)
for src,dst in [('calibration_label_train.png','Figure_S1_Label_Training.png'),('calibration_unit_deployment.png','Figure_S2_Unit_Deployment.png')]:
    shutil.copyfile(a.results/'v6_followup'/src,out/dst)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
navy='#24496b';teal='#007c83';orange='#c47b42';gray='#a5a9ad'
fig,axs=plt.subplots(1,2,figsize=(9.2,4.4),layout='constrained')
policies=['calibration_only','forced_repair','decision_gate','gate_partial_60']; labels=['Recalibrate\nonly','Forced\nrepair','Validated\ngate','Gate: 60%\nresolution']
h=g[g.selection.eq('shared_bundle')].groupby('policy')[['spent','test_brier_gain']].mean().reindex(policies)
for ax,col,title in zip(axs,['spent','test_brier_gain'],['A. Mean hypothetical cost','B. Mean held-out Brier improvement']):
 v=h[col].to_numpy()*(1000 if col=='test_brier_gain' else 1)
 bars=ax.bar(range(4),v,color=[gray,orange,teal,navy],width=.66)
 ax.set_xticks(range(4),labels,fontsize=9);ax.set_title(title,loc='left',fontweight='bold',fontsize=11); ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True);ax.set_ylim(0,max(v)*1.23);ax.bar_label(bars,fmt='%.3f' if col=='test_brier_gain' else '%.2f',padding=4,fontsize=9)
 ax.set_ylabel('Cost units per scenario' if col=='spent' else 'Brier gain × 1,000')
fig.savefig(out/'Figure4_Fixed_Model_Repair_Tradeoff.png',dpi=300);plt.close(fig)

fig,ax=plt.subplots(figsize=(9,5.7),layout='constrained');ax.set_xlim(0,10);ax.set_ylim(0,7.2);ax.axis('off')
def box(x,y,w,h,txt,color=navy,fs=9.6):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=.1',facecolor='white',edgecolor=color,linewidth=1.7))
 ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color='#182b3a',wrap=True)
def arrow(x,y,X,Y):ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=11,linewidth=1.25,color='#65717e'))
box(2.2,6.25,5.6,.63,'Four public clinical datasets\nRecorded outcomes and fixed reference inputs')
arrow(5,6.25,5,5.93);box(2.2,5.25,5.6,.68,'Split by record / source set / survey wave\nGenerate fault masks within partitions')
for x in [1.5,5,8.5]:arrow(5,5.25,x,4.92)
box(.15,4.12,2.7,.78,'Training\nFit LR and HGB on\nreference or altered inputs')
box(3.45,4.12,3.1,.78,'Validation\nTrusted outcome labels;\nfeatures may be altered')
box(7.15,4.12,2.7,.78,'Test\nReference outcomes;\nno policy selection')
arrow(1.5,4.12,1.5,3.67);arrow(5,4.12,5,3.67);arrow(8.5,4.12,8.5,1.5)
box(.15,2.73,2.7,.9,'Stage/dose contrasts\nTraining, deployment, both\nRaw and recalibrated',teal,9.1)
box(3.45,2.73,3.1,.9,'Gate validation: disjoint thirds\nCalibration → candidate selection\n→ independent benefit check',teal,9.1)
arrow(5,2.73,5,2.31)
box(3.45,1.53,3.1,.76,'Choose repair only if\nvalidation Brier gain\nlower bound > 0',teal,9.1)
arrow(1.5,2.73,1.5,1.25);arrow(5,1.53,5,1.25);arrow(8.5,1.5,8.5,1.25)
box(.15,.22,9.7,1.02,'Evaluate on fixed test records and outcomes\nExcess Brier, AUROC, calibration intercept/slope;\nrepair gain and illustrative resource trade-off.',navy,10)
fig.savefig(out/'Figure1_Workflow.png',dpi=300);plt.close(fig)
