#!/usr/bin/env python3
"""Rebuild all numbered manuscript and supplementary tables from aggregate scenario outputs."""
import argparse, csv, json, re
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--results',type=Path,required=True)
p.add_argument('--aggregate',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
TABLES=args.aggregate
def zread(n):return pd.read_csv(args.results/'v6_followup'/n)
def read(n):return pd.read_csv(TABLES/n)
C=zread('heldout_calibration.csv')
G=zread('fixed_model_gate.csv')
GS=zread('fixed_model_gate_summary.csv')
K=pd.read_csv(args.results/'v6_matched/key_contrast_repeat_metrics.csv')
M=json.loads((args.results/'v6_calibrated/metadata.json').read_text())
def table(doc,caption,headers,rows,widths=None,foot=None,fontsize=9.5):
    number=re.search(r'Table (S?\d+[AB]?)\.',caption).group(1)
    with (args.out/f'Table_{number}.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
doc=s=None

Coh = read('Table1_Cohorts.csv')
ref = read('TableS1_Reference_Performance.csv')
DS = {'diabetes': 'Diabetes', 'support': 'SUPPORT2', 'icu': 'PhysioNet ICU', 'nhanes': 'NHANES'}
FORDER = [('label', 'train'), ('unit', 'deployment'), ('unit', 'both'), ('linkage', 'deployment'), ('missing', 'deployment')]
FD = {('label', 'train'): 'Label, training', ('unit', 'deployment'): 'Unit, deployment', ('unit', 'both'): 'Unit, both', ('linkage', 'deployment'): 'Linkage, deployment', ('missing', 'deployment'): 'Missingness, deployment'}
def dlab(x):
    return DS.get(x, x)
def fnum(x, n=4):
    return f'{x:.{n}f}'
def pp(x):
    return f'{x * 100:+.2f}'
def pcent(x):
    return f'{x * 100:.1f}%'
def doc_start(supp=False):
    doc = Document(W)
    orig = list(doc.paragraphs)
    body = doc._element.body
    sect = body.sectPr
    for el in list(body):
        if el is not sect:
            body.remove(el)

    def cp(i, text=None):
        e = deepcopy(orig[i]._p)
        body.insert(body.index(sect), e)
        p = Paragraph(e, doc._body)
        if text is not None:
            if p.runs:
                p.runs[0].text = text
                for rr in p.runs[1:]:
                    rr.text = ''
            else:
                p.add_run(text)
        return p
    if supp:
        p = cp(0, 'Supplementary Material')
        p.paragraph_format.space_after = Pt(12)
        p = doc.add_paragraph(orig[0].text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(16)
    else:
        for i in range(5):
            cp(i)
        doc.add_page_break()
    for s in doc.sections:
        if not s.page_width:
            s.page_width = Inches(8.5)
        if not s.page_height:
            s.page_height = Inches(11)
    doc.core_properties.title = 'Supplementary material – ' + orig[0].text if supp else orig[0].text
    doc.core_properties.subject = 'Healthcare data quality simulation study'
    doc.core_properties.comments = 'Revised V6 manuscript draft based on reproduced analysis.'
    return doc
rows = []
for _, r in Coh.iterrows():
    rows.append([r.dataset, f'{r.total:,}', f'{r.train_n:,} ({r.train_events:,})', f'{r.calibration_validation_n:,} ({r.validation_events:,})', f'{r.test_n:,} ({r.test_events:,})', f'{r.test_event_fraction * 100:.1f}%'])
rows.append(['Total', f"{Coh.total.sum():,}", f"{Coh.train_n.sum():,} ({Coh.train_events.sum():,})", f"{Coh.calibration_validation_n.sum():,} ({Coh.validation_events.sum():,})", f"{Coh.test_n.sum():,} ({Coh.test_events.sum():,})", '—'])
table(doc, 'Table 1. Dataset sizes, partition sizes and recorded event counts.', ['Dataset', 'Total N', 'Train (events)', 'Validation (events)', 'Test (events)', 'Test event %'], rows, [1.44, 0.65, 1.18, 1.18, 1.18, 1.12], 'Counts are unweighted. Event fractions are record counts, not survey-weighted rates. The total sums records across four different sources and does not establish 61,900 unique persons.')
table(doc, 'Table 2. Fault streams and their implementation.', ['Fault mechanism', 'Eligible stage(s)', 'Implementation'], [['Label discordance', 'Training only', 'Flip recorded binary target for selected training rows (symmetric 0↔1 noise).'], ['Missing values', 'Training, deployment or both', 'Set predefined three-field block to missing for selected rows.'], ['Block linkage error', 'Training, deployment or both', 'Substitute a coherent three-field block from another selected record within the same age band.'], ['Unit mismatch', 'Training, deployment or both', 'Apply a field-specific affine conversion to selected observed values without changing the expected unit.'], ['Binary coding inversion', 'Training, deployment or both', 'Invert one observed binary-coded input (0↔1).'], ['Conflicting duplication', 'Training only', 'Append selected training rows, with opposite current label and copied weight.'], ['Generic numeric noise (additional screen)', 'Training, deployment or both', 'Add zero-mean Gaussian perturbation with standard deviation equal to training SD of the selected numerical field.']], [1.46, 1.44, 3.85], 'Specific variables and conversions are in Supplementary Table S1. Generic noise is an illustrative sensitivity mechanism, not one of the six repairable streams.')
rows = []
for fault, stage in FORDER:
    subset = K[(K.fault == fault) & (K.stage == stage)]
    raw = subset[subset.calibration == 'raw']
    cal = subset[subset.calibration == 'recalibrated']
    rows.append([FD[fault, stage], fnum(raw.delta_brier.mean(), 6), fnum(cal.delta_brier.mean(), 6), pp(raw.delta_auc.mean()), pp(cal.delta_auc.mean()), f'{(raw.boot_p05 > 0).sum()}/24', f'{(cal.boot_p05 > 0).sum()}/24'])
table(doc, 'Table 3. Repeated 20% nominal fault contrasts before and after recalibration.', ['Fault, stage', 'Raw Δ Brier', 'Recal. Δ Brier', 'Raw Δ AUROC (pp)', 'Recal. Δ AUROC (pp)', 'Raw CI > 0', 'Recal. CI > 0'], rows, [1.41, 0.88, 0.88, 0.94, 0.94, 0.85, 0.85], 'Each contrast has 24 cells (4 datasets × 2 models × 3 masks). Δ Brier = altered minus matching reference; positive is worse. Δ AUROC = altered minus reference; negative is worse. CI > 0 counts central 90% conditional paired Brier intervals entirely above zero (no multiplicity adjustment). Means are descriptive equal-cell averages.')
rows = []
for fault, stage in FORDER:
    a = C[(C.fault == fault) & (C.stage == stage) & (C.calibration == 'raw')]
    b = C[(C.fault == fault) & (C.stage == stage) & (C.calibration == 'recalibrated')]
    rows.append([FD[fault, stage], fnum(a.calibration_in_large.abs().mean(), 3), fnum(b.calibration_in_large.abs().mean(), 3), fnum((a.calibration_slope - 1).abs().mean(), 3), fnum((b.calibration_slope - 1).abs().mean(), 3), f'{(b.delta_brier > 0).sum()}/24'])
table(doc, 'Table 4. Held-out calibration diagnostics in repeated fault scenarios.', ['Fault, stage', 'Raw mean |CITL|', 'Recal. mean |CITL|', 'Raw mean |slope−1|', 'Recal. mean |slope−1|', 'Residual Brier excess > 0'], rows, [1.41, 1.0, 1.0, 1.1, 1.1, 1.14], 'CITL = calibration-in-the-large logistic offset intercept, ideal 0; joint calibration slope ideal 1. Means summarize 24 scenario cells equally, not a single fitted aggregate calibration model. Positive residual Brier excess indicates poorer probability accuracy.')
gg = G[G.selection == 'shared_bundle']
rows = []
for name, lab in [('calibration_only', 'Recalibration only'), ('forced_repair', 'Forced selected repair'), ('decision_gate', 'Validation gate'), ('gate_partial_60', 'Gate, 60% suppression')]:
    a = gg[gg.policy == name]
    improvement = a.test_brier_gain
    rows.append([lab, fnum(a.spent.mean(), 3), fnum(a.test_brier.mean(), 6), fnum(improvement.mean(), 6), fnum(a.test_auc.mean(), 4), f'{(improvement > 1e-12).sum()}/{(improvement < -1e-12).sum()}/{(improvement.abs() <= 1e-12).sum()}'])
table(doc, 'Table 5. Fixed-model shared-candidate repair policy comparisons (144 cells per policy).', ['Policy', 'Mean cost', 'Mean Brier', 'Mean Brier gain', 'Mean AUROC', 'Improved / worse / tie'], rows, [1.65, 0.85, 1.05, 1.05, 0.9, 1.25], 'Gain is the recalibration-only Brier minus policy Brier. Cost units are hypothetical; same accepted cost charged for partial resolution. Improvement/tie threshold is ±10⁻¹². Cells share records and masks. Means are scenario means, not independent patient-level estimates.')
sq = GS[GS.selection == 'shared_bundle'].set_index('group')
rows = []
for k in ['all', 'lr', 'hgb', 'diabetes', 'support', 'icu', 'nhanes']:
    v = sq.loc[k]
    rows.append([{'all': 'All', 'lr': 'LR', 'hgb': 'HGB', **DS}[k], str(int(v.n)), f'{int(v.accepted_improve)}/{int(v.accepted)}', fnum(v.mean_gate_gain, 6), pcent(v.cost_saved), pcent(v.gain_retained)])
table(doc, 'Table 6. Fixed-model gate results by model class and cohort (shared candidate).', ['Group', 'Cells', 'Improved / approved', 'Mean Brier gain', 'Cost reduction', 'Forced gain retained'], rows, [1.47, 0.57, 1.13, 1.2, 1.12, 1.26], 'Model rows and dataset rows each partition the same 144 cells, so they must not be added together. All values are descriptive; the accepted failure is reported in text.')
rows = []
for key, meta in M['dataset'].items():
    rows.append([dlab(key), ', '.join(meta['features']), ', '.join(meta['missing']), ', '.join(meta['link']), meta['unit'] + '; ' + str(meta['scale']) + '×x+' + str(meta['offset']), meta['code']])
table(s, 'Supplementary Table S1. Model predictors and dataset-specific fault mappings.', ['Dataset', 'Input fields', 'Missing block', 'Linkage block', 'Unit transform', 'Code'], rows, [0.8, 2.15, 1.03, 1.03, 1.05, 0.69], 'Label and duplicate faults affect training labels/rows only. Field names appear as in the executable source. Age bands use the configured age field. Physiologic variables use medians of finite nonnegative observations within the relevant window. For NHANES BP, paired valid readings are averaged after omitting the first valid pair if multiple are available.', fontsize=8.7)
table(s, 'Supplementary Table S2. Recorded-input reference performance and calibration.', ['Dataset', 'Model', 'Mode', 'Brier', 'AUROC', 'AP', 'Sensitivity', 'Specificity', 'CITL', 'Slope'], [[dlab(r.dataset), r.model.upper(), r.calibration, fnum(r.test_brier), fnum(r.test_auc), fnum(r.test_ap), fnum(r.sensitivity, 3), fnum(r.specificity, 3), fnum(C[(C.dataset == r.dataset) & (C.model == r.model) & (C.fault == 'reference') & (C.calibration == r.calibration)].iloc[0].calibration_in_large, 3), fnum(C[(C.dataset == r.dataset) & (C.model == r.model) & (C.fault == 'reference') & (C.calibration == r.calibration)].iloc[0].calibration_slope, 3)] for _, r in ref.iterrows()], [1.04, 0.48, 0.83, 0.58, 0.57, 0.54, 0.69, 0.72, 0.67, 0.63], 'Reference metrics come from the stage screen; intercept/slope from the matched follow-up using the same reference split and calibrator. Sensitivity/specificity use a threshold chosen at at least 80% validation specificity. CITL = calibration-in-the-large; AP = average precision.', fontsize=8.8)
rows = []
for (ds, m, fault, stage), gr in K.groupby(['dataset', 'model', 'fault', 'stage'], sort=False):
    a = gr[gr.calibration == 'raw']
    b = gr[gr.calibration == 'recalibrated']
    rows.append([dlab(ds), m.upper(), FD[fault, stage], fnum(a.delta_brier.mean(), 6), fnum(b.delta_brier.mean(), 6), pp(b.delta_auc.mean()), f'{(b.boot_p05 > 0).sum()}/3', f'{fnum(b.boot_p05.min(), 5)} to {fnum(b.boot_p95.max(), 5)}'])
table(s, 'Supplementary Table S3. Repeated 20% contrasts by dataset/model (three masks each).', ['Dataset', 'Model', 'Fault, stage', 'Raw excess', 'Recal. excess', 'Recal. Δ AUC pp', 'CI >0', 'CI endpoints range'], rows, [0.95, 0.52, 1.22, 0.83, 0.83, 0.82, 0.48, 1.1], 'Excess Brier relative to matched reference. CI >0 counts conditional 90% test bootstrap intervals above zero. Endpoint range spans the smallest lower and largest upper limit of three separate mask-specific intervals; it is NOT a confidence interval for the mean. Full mask-level intervals are in v6_matched/key_contrast_repeat_metrics.csv.', fontsize=8.4)
dose = read('TableS3_Dose_Stage.csv')
rows = []
for (fault, stage, rate), g in dose.groupby(['fault', 'stage', 'rate'], sort=True):
    a = g[g.calibration == 'raw'].iloc[0]
    b = g[g.calibration == 'recalibrated'].iloc[0]
    rows.append([fault.replace('_', ' '), stage, f'{rate * 100:.0f}%', fnum(a.mean_excess_brier, 6), fnum(b.mean_excess_brier, 6), pp(a.mean_auc_change), pp(b.mean_auc_change)])
table(s, 'Supplementary Table S4. Single-mask stage and dose results (eight cells per condition).', ['Fault', 'Stage', 'Rate', 'Raw Δ Brier', 'Recal. Δ Brier', 'Raw Δ AUC pp', 'Recal. Δ AUC pp'], rows, [1.05, 0.9, 0.56, 1.05, 1.05, 1.07, 1.07], 'Equal-cell means across four datasets and two models. Rates are nominal; eligible counts may cap actual selected records. Not repeated mask estimates.', fontsize=8.8)
rows = []
for (ds, model, fault, stage), g in C[C.fault != 'reference'].groupby(['dataset', 'model', 'fault', 'stage'], sort=False):
    a = g[g.calibration == 'raw']
    b = g[g.calibration == 'recalibrated']
    rows.append([dlab(ds), model.upper(), FD[fault, stage], fnum(a.calibration_in_large.mean(), 3), fnum(b.calibration_in_large.mean(), 3), fnum(a.calibration_slope.mean(), 3), fnum(b.calibration_slope.mean(), 3), fnum(a.mean_gap.mean(), 4), fnum(b.mean_gap.mean(), 4)])
table(s, 'Supplementary Table S5. Calibration diagnostics averaged across three matched fault masks.', ['Dataset', 'Model', 'Fault, stage', 'Raw CITL', 'Recal. CITL', 'Raw slope', 'Recal. slope', 'Raw gap', 'Recal. gap'], rows, [0.84, 0.48, 1.2, 0.77, 0.77, 0.68, 0.68, 0.66, 0.67], 'CITL is the logistic offset intercept (ideal 0), slope is the joint calibration slope (ideal 1), and gap is mean predicted probability minus observed event frequency. Signed arithmetic means may hide heterogeneity; model/mask coefficients and joint intercepts are provided in heldout_calibration.csv. All validation Platt slopes were positive; constrained sensitivity was numerically identical.', fontsize=8.7)
gate = read('Table3_Gate_and_Cost.csv')
rows = []
for _, r in gate[gate.dataset == 'all'].iterrows():
    rows.append([r.policy.replace('_', ' '), fnum(r.mean_cost, 3), fnum(r.mean_brier_gain, 6), pp(r.mean_auc_gain), f'{r.brier_improved}/{r.brier_worsened}/{r.brier_tied}'])
table(s, 'Supplementary Table S6A. Model-selecting gate (72 cells per policy).', ['Policy', 'Mean cost', 'Mean Brier gain', 'Mean AUROC gain pp', 'Better/worse/tie'], rows, [2.1, 0.95, 1.2, 1.25, 1.25], 'Model class selected independently for baseline and repair; not a pure fixed-model comparison. Shared candidate and baseline classes differed in 23/72 scenarios, including 18 of 40 accepted repairs.')
rows = []
for sel in ['shared_bundle', 'within_model_bundle']:
    for _, r in GS[(GS.selection == sel) & GS.group.isin(['all', 'lr', 'hgb', 'diabetes_lr', 'diabetes_hgb', 'support_lr', 'support_hgb', 'icu_lr', 'icu_hgb', 'nhanes_lr', 'nhanes_hgb'])].iterrows():
        rows.append([sel.replace('_', ' '), r.group.replace('_', ' '), r.n, f'{r.accepted_improve}/{r.accepted}', fnum(r.mean_gate_gain, 6), fnum(r.mean_partial_gain, 6), pcent(r.cost_saved), pcent(r.gain_retained)])
table(s, 'Supplementary Table S6B. Fixed-model shared- and within-model-candidate sensitivity.', ['Selection', 'Group', 'N', 'Better / accepted', 'Gate gain', 'Partial gain', 'Cost saved', 'Gain retained'], rows, [1.13, 1.05, 0.44, 0.87, 0.9, 0.9, 0.73, 0.73], 'Rows repeat the same underlying scenario cells across groupings; do not sum them. Partial gain assumes accepted full gate with 60% suppression and same cost. Full decisions including candidate names, costs and validation lower bounds are in fixed_model_gate.csv.', fontsize=8.5)
rk = read('TableS4_Rank_Instability.csv')
table(s, 'Supplementary Table S7A. Isolated-vs-mixed fault rank changes.', ['Mode', 'Cells', 'Top rank changed', 'Mean Kendall tau'], [[r.calibration, int(r.n), int(r.n_top_changed), fnum(r.mean_kendall_tau, 3)] for _, r in rk.iterrows()], [1.8, 1, 1.7, 2.25])
inv = read('TableS5_Interaction_Selection.csv')
table(s, 'Supplementary Table S7B. Pairwise bundle selection versus alternative strategies.', ['Mode', 'Alternative', 'Cells', 'Wins', 'Losses', 'Ties', 'Mean Brier gain'], [[r.calibration, r.comparison.replace('_', ' '), r.scenarios, r.pairwise_wins, r.pairwise_losses, r.ties, fnum(r.mean_pairwise_brier_gain, 6)] for _, r in inv.iterrows()], [1.08, 1.72, 0.6, 0.6, 0.6, 0.6, 1.55], 'Pairwise gain = alternative test Brier minus pairwise-selected test Brier. No blanket superiority demonstrated; these are validation-selected strategies evaluated on shared test records, not independent trials.')
ss = read('TableS6_Observed_Source_Substitution.csv')
rows = []
for _, r in ss[(ss.calibration == 'recalibrated') & (ss.state > 0)].iterrows():
    rows.append([dlab(r.dataset), r.model.upper(), r.stage.replace('_', ' '), r.alternate_sources.replace('_', ' ').replace('+', ' + '), fnum(r.excess_brier, 6), pp(r.delta_auc)])
table(s, 'Supplementary Table S8. Recalibrated performance for observed alternate source combinations.', ['Dataset', 'Model', 'Stage', 'Alternate source blocks', 'Δ Brier', 'Δ AUC pp'], rows, [0.75, 0.48, 1.03, 2.84, 0.85, 0.8], 'The reference for NHANES uses measured anthropometry, later paired BP summary and expanded disease ascertainment; ICU uses 24-hour medians. NHANES subset requires nonmissing counterparts. These are different observed input definitions, not adjudicated failures. Full raw and recalibrated output is in source_substitution_metrics.csv.', fontsize=8.4)
ag = read('TableS7_Matched_Age_Scenarios.csv')
table(s, 'Supplementary Table S9. Mean recalibrated changes under matched uniform and older-weighted exposure.', ['Scenario', 'Group', 'Δ Brier', 'Δ AUC pp', 'Δ sens. pp', 'Δ spec. pp', 'Δ mean gap'], [[r.scenario.replace('_', ' '), r.group, fnum(r.delta_brier, 6), pp(r.delta_auc), pp(r.delta_sensitivity), pp(r.delta_specificity), fnum(r.delta_gap, 5)] for _, r in ag[ag.calibration == 'recalibrated'].iterrows()], [1.22, 0.69, 0.96, 0.95, 0.95, 0.95, 1.03], 'Equal-cell means across datasets, models and three masks. Label suppression uses same rounded 30% count among recorded positive training outcomes; missing block removal uses up to 10% complete-block candidates. Older-weighted sampling weights ≥65 records three times higher. Group metrics use a validation-derived threshold targeting at least 80% specificity, not a clinical threshold.')
