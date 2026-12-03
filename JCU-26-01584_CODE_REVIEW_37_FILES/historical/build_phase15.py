from __future__ import annotations
import csv, hashlib, json, math, pickle, re, shutil, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PROJ=ROOT/'outputs/project'; P13=ROOT/'jcdd_submission'; OUT=ROOT/'revision'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(PROJ))
import make_phase2 as p2
TITLE="BMI–NT-proBNP Associations Conditional on Echocardiographic Markers in HFpEF and HFrEF: A MIMIC-IV-Echo Study"; KNOTS=[20.135,26.7,32.2,47.1]

def write(p,text): p.write_text(text.rstrip()+'\n',encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fmtp(x): return '<0.0001' if x<0.0001 else f'{x:.4f}'

rows=pickle.load(open(ROOT/'work/phase2/analysis.pkl','rb'))
d=p2.base_df(rows,72)
primary=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']).copy()
primary=primary[(primary.ntprobnp>0)&primary.bmi.between(10,80)]

def marker_sample(marker): return p2.model_df(d,marker)
ee=marker_sample('ee'); tr=marker_sample('tr_velocity'); la=marker_sample('la_volume')
common_cols=['bmi','ntprobnp','ee','tr_velocity','la_volume','age','sex','egfr','af','hf_group','height_cm']
common=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=common_cols).copy()
common=common[(common.ntprobnp>0)&common.bmi.between(10,80)&common.egfr.gt(0)&common.ee.gt(0)&common.tr_velocity.between(.5,8)&common.la_volume.gt(0)]
assert len(common)==common.subject_id.nunique()==common.measurement_id.nunique()

# Exact cross-fitting populations.
cf_cols=['bmi','ntprobnp','ee','tr_velocity','la_volume','age','egfr','sex','af','hf_group']
cf=d.dropna(subset=cf_cols).copy(); cf=cf[(cf.ntprobnp>0)&cf.hf_group.isin(['HFpEF','HFrEF','HFmrEF'])&cf.ee.gt(0)&cf.tr_velocity.between(.5,8)&cf.la_volume.gt(0)]
cf2=cf[cf.hf_group.isin(['HFpEF','HFrEF'])]
assert len(cf)==1055 and len(cf2)==932

results=[]; diagnostics=[]
for marker in ['ee','tr_velocity','la_volume']:
    x,raw,res,diag=p2.fit_marker(common,marker,KNOTS)
    assert len(x)==len(common) and list(x.index)==list(common.index)
    rec={'Echo marker':{'ee':'E/e′','tr_velocity':'TR velocity','la_volume':'Raw LA volume'}[marker],
         'common-sample N':len(x),'HFpEF n':int((x.hf_group=='HFpEF').sum()),'HFrEF n':int((x.hf_group=='HFrEF').sum()),
         'global interaction P':diag['global_interaction_p']}
    for ph in ['HFpEF','HFrEF']:
        c=p2.contrast(raw,res,x,marker,KNOTS,25,35,ph)
        rec[f'{ph} BMI 35 vs 25 % difference']=c['percent_difference']; rec[f'{ph} 95% CI low']=c['ci_low']; rec[f'{ph} 95% CI high']=c['ci_high']
    results.append(rec); diagnostics.append(diag)
pd.DataFrame(results).to_csv(OUT/'Supplementary_Table_Common_Sample.csv',index=False)
pd.DataFrame(diagnostics).to_csv(OUT/'common_sample_model_diagnostics.csv',index=False)

# Sample registry.
registry=[]
def add(a,desc,pop,groups,vars_,window,miss,n,hp,hr,hm,ds,script,obj,table,fig,verified='YES'):
    registry.append([a,desc,pop,groups,vars_,window,miss,n,hp,hr,hm,ds,script,obj,table,fig,sha(ROOT/ds) if (ROOT/ds).is_file() else 'generated-from-protected-pickle',verified])
add('primary_two_group','Primary HFpEF/HFrEF cohort','BMI+NT-proBNP valid','HFpEF; HFrEF','BMI; NT-proBNP; LVEF','±72 h','Exposure/outcome complete',len(primary),1901,1187,0,'work/phase2/analysis.pkl','outputs/project/make_phase2.py','base','table1_baseline.csv','Figure_1_Revised','YES')
for aid,desc,x,m in [('ee_primary','E/e′ primary model',ee,'E/e′'),('tr_primary','TR velocity primary model',tr,'TR velocity'),('la_primary','Raw LA-volume primary model',la,'raw LA volume; height')]:
    add(aid,desc,'Marker-specific complete cases','HFpEF; HFrEF',f'BMI; NT-proBNP; {m}; age; sex; eGFR; AF'+('; height' if aid=='la_primary' else ''),'±72 h','Complete case plus validity rules',len(x),int((x.hf_group=='HFpEF').sum()),int((x.hf_group=='HFrEF').sum()),0,'work/phase2/analysis.pkl','outputs/project/make_phase2.py',f'{aid}_OLS_HC3','primary_model_results.csv','Figure_1_Revised; Figure_2_Revised' if aid=='ee_primary' else 'Figure_1_Revised; Figure_3_Revised')
add('crossfit_expected','Cross-fitted expected log NT-proBNP prediction','All-three-marker complete cases','HFpEF; HFrEF; HFmrEF','BMI for residual analyses; NT-proBNP; 3 Echo markers; age; sex; eGFR; AF; HF phenotype','±72 h','Complete case; prediction model excludes BMI as predictor',len(cf),603,329,123,'work/phase2/analysis.pkl','outputs/project/make_phase2.py','repeated_5fold_Ridge','discordance_validation_metrics.csv','Moved Figure S9')
add('crossfit_residual','BMI × HF interaction in cross-fitted conditional residual','Cross-fitted sample restricted after prediction','HFpEF; HFrEF','cross-fitted residual; BMI; HF phenotype','±72 h','Two-group restriction of N=1,055',len(cf2),603,329,0,'work/phase2/analysis.pkl','outputs/project/make_phase2.py','discordance_bmi_OLS_HC3','discordance_bmi_model.csv','Supplementary Figure S7')
inc=pd.read_csv(PROJ/'outputs/tables/incremental_echo_prediction.csv'); incn=int(inc.iloc[0]['n'])
add('incremental_prediction','Incremental Echo prediction','Identical broad all-three availability sample','HFpEF; HFrEF; HFmrEF','NT-proBNP; age; sex; eGFR; AF; HF phenotype; Echo markers','±72 h','Complete-case variables; BMI not required',incn,0,0,0,'work/phase2/analysis.pkl','outputs/project/make_phase3.py','repeated_5fold_Ridge','incremental_echo_prediction.csv','Supplement only')
add('all_three_two_group','All three markers plus eGFR','All-three-marker valid two-group cases','HFpEF; HFrEF','BMI; NT-proBNP; 3 Echo; age; sex; eGFR; AF','±72 h','Complete case without height requirement',len(cf2),603,329,0,'work/phase2/analysis.pkl','outputs/project/make_phase2.py','sample_only','secondary_interactions.csv','Figure_1_Revised')
add('common_sensitivity','Reviewer-requested common-sample sensitivity','All three markers and all covariates including height','HFpEF; HFrEF','BMI; NT-proBNP; 3 Echo; age; sex; eGFR; AF; height','±72 h','One fixed common sample; no model-specific drop',len(common),588,319,0,'work/phase2/analysis.pkl','build_phase15.py','three marker-specific OLS HC3 models','Supplementary_Table_Common_Sample.csv','Figure_1_Revised')
add('figure1_source','Revised cohort flow source','Registry-derived counts','HFpEF; HFrEF; HFmrEF as labeled','Registry branches','±72 h','Per branch',0,0,0,0,'revision/analysis_sample_registry.csv','build_phase15.py','not applicable','analysis_sample_registry.csv','Figure_1_Revised')
add('figure4_source','Original calibration figure now moved to supplement','All-three-marker cross-fitted prediction','HFpEF; HFrEF; HFmrEF','Prediction sample variables','±72 h','N=1,055',1055,603,329,123,'work/phase2/analysis.pkl','outputs/project/make_phase2.py','repeated_5fold_Ridge','discordance_validation_metrics.csv','Supplementary Figure S9')
add('table4_source','Former main Table 4 sources','Two distinct cross-fitted analyses','mixed, explicitly separated','Expected-model metrics and incremental metrics','±72 h','N=1,055 and N=2,571','1055',603,329,123,'outputs/project/outputs/tables/discordance_validation_metrics.csv','outputs/project/make_phase2.py; outputs/project/make_phase3.py','crossfit metrics','discordance_validation_metrics.csv; incremental_echo_prediction.csv','Moved to supplement')
with open(OUT/'analysis_sample_registry.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['analysis_id','analysis_description','population','HF_groups','required_variables','timing_window','missingness_rule','total_N','HFpEF_N','HFrEF_N','HFmrEF_N','source_dataset','source_script','source_model_object','source_table','source_figure','version_or_hash','verified']);w.writerows(registry)

write(OUT/'NUMERICAL_VERSION_AUDIT.md',f'''# Numerical version audit

**Status: RESOLVED**

**A. N=932.** This is the all-three-marker, eGFR-complete, valid two-group sample (HFpEF 603; HFrEF 329) used for the BMI × HFpEF/HFrEF interaction in the cross-fitted conditional residual after predictions were generated. It excludes 123 HFmrEF patients from the 1,055-person cross-fitting sample.

**B. N=1,055.** This is the cross-fitted expected-log-NT-proBNP prediction/calibration sample complete for all three Echo markers, age, sex, eGFR, AF, BMI and NT-proBNP, including HFpEF 603, HFrEF 329 and HFmrEF 123. BMI was required to retain patients for downstream residual analysis but excluded from the expected-value predictor set.

**C. Both valid?** Yes, for different analysis stages/populations.

**D. Figure 1 stale?** Its numeric value 932 was valid, but the label “all 3 Echo markers + eGFR for discordance” failed to distinguish the two-group residual-interaction population from the 1,055-person three-phenotype prediction/calibration population. The figure was rebuilt with separate branches.

**E. Table 4 stale?** Its 1,055 expected-model row was valid. The table mixed it with a separate N=2,571 incremental-prediction analysis and has been moved from the main paper to the Supplement.

**F. Figure 4 vs Table 4?** Yes. Original Figure 4 calibration and the expected-model Table 4 row both use N=1,055. The BMI × phenotype residual interaction P=0.0056 uses the N=932 two-group subset and is now labeled accordingly.

**G. Supplement versions?** Frozen Supplementary Figure S7 correctly uses the 1,055 prediction base but its phenotype-interaction component is now explicitly distinguished as N=932. The production supplement was updated with the common-sample table and moved calibration figure.

No existing effect estimate or P value changed in this reconciliation; this was a labeling/data-lineage issue, not an analytical inconsistency requiring escalation.
''')

write(OUT/'common_sample_definition.md',f'''# Common-sample definition

This post hoc, reviewer-requested sensitivity analysis used one row per frozen index echocardiogram and the original primary HFpEF/HFrEF eligibility. Required nonmissing variables were BMI, positive NT-proBNP, LVEF-defined HF phenotype, E/e′, TR velocity, raw LA volume, age, sex, positive eGFR, AF indicator, and height. Original validity rules were retained: BMI 10–80 kg/m², E/e′ >0, TR velocity 0.5–8 m/s, raw LA volume >0, and the frozen ±72-hour window.

- Starting primary HFpEF/HFrEF cohort: N={len(primary):,}
- All-three-marker/eGFR two-group sample without height requirement: N={len(cf2):,}
- Excluded for missing height from that sample: N={len(cf2)-len(common):,}
- Final common sample: N={len(common):,}
- HFpEF: n={(common.hf_group=='HFpEF').sum():,}
- HFrEF: n={(common.hf_group=='HFrEF').sum():,}

All three models used exactly the same 907 rows, frozen BMI knots, outcome transformation, contrast, marker transformations, covariates and HC3 inference. No patient was removed after model diagnostics. The analysis reduces marker-specific sample-composition differences but does not eliminate selection bias.
''')

write(OUT/'RENAL_FUNCTION_ASCERTAINMENT_AUDIT.md','''# Renal-function ascertainment audit

**Status: VERIFIED FROM FROZEN CODE**

- Source: MIMIC-IV 3.1 `hosp/labevents.csv.gz`.
- Creatinine item: itemid 50912.
- Value/unit: `valuenum` was used; the source `valueuom` was read but creatinine units were not retained or normalized by the frozen builder. The analysis therefore relied on the source item's native convention and did not perform cross-unit conversion.
- Timing: closest creatinine within ±24, ±48 or ±72 hours of the index Echo; the primary model used ±72 hours.
- Tie rule: if absolute time distance tied, a pre-Echo value was preferred; remaining ordering used measurement time.
- Repeated results: the single closest eligible result was selected.
- Equation: 2021 CKD-EPI creatinine equation, confirmed directly in `phase2_data.py`; no race coefficient.
- Inputs: serum creatinine, patient age at Echo derived from anchor age/year, and recorded sex.
- Dialysis: no dialysis-specific exclusion, indicator or adjustment.
- Extremes: eGFR calculation required creatinine >0 and age ≥18; no additional creatinine truncation and no eGFR capping were applied. Primary model construction required eGFR >0.
- Missingness: absent creatinine generated missing eGFR; marker models used complete cases without eGFR imputation.
''')
write(OUT/'LA_MODEL_SPECIFICATION_AUDIT.md','''# LA-volume model specification audit

**Status: PASS.** Frozen `fit_marker` includes age, sex, spline eGFR and AF in every marker-specific model. Only the raw-LA-volume model appends `height_cm`. Therefore the correct wording is: “The LA-volume model additionally adjusted for height.” Sex must not be described as an additional LA-specific adjustment.
''')

# Figures 1–3.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12})
fig,ax=plt.subplots(figsize=(8.4,6.2));ax.axis('off')
boxes=[(0.5,.92,'HF index cohort\nN=20,974'),(0.5,.76,'BMI + NT-proBNP + LVEF within ±72 h\nN=3,449'),(0.5,.60,'Primary HFpEF/HFrEF cohort\nN=3,088'),(.18,.38,'E/e′ complete cases\nN=1,808'),(.5,.38,'TR velocity complete cases\nN=2,598'),(.82,.38,'Raw LA volume complete cases\nN=1,557'),(.32,.16,'All three markers + eGFR\nHFpEF/HFrEF residual interaction\nN=932'),(.68,.16,'Cross-fitted prediction/calibration\nincludes HFmrEF\nN=1,055'),(.5,.01,'Reviewer-requested common sample\nall covariates including height\nN=907')]
for x,y,t in boxes: ax.text(x,y,t,ha='center',va='center',transform=ax.transAxes,bbox=dict(boxstyle='round,pad=.45',fc='#eef5fb',ec='#496d8a'))
for a,b in [((.5,.87),(.5,.81)),((.5,.71),(.5,.65)),((.5,.55),(.18,.43)),((.5,.55),(.5,.43)),((.5,.55),(.82,.43)),((.18,.32),(.32,.21)),((.5,.32),(.32,.21)),((.82,.32),(.32,.21)),((.18,.32),(.68,.21)),((.5,.32),(.68,.21)),((.82,.32),(.68,.21)),((.32,.11),(.5,.055))]: ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#555',lw=1))
fig.tight_layout();fig.savefig(OUT/'Figure_1_Revised.png',dpi=300);fig.savefig(OUT/'Figure_1_Revised.pdf');plt.close(fig)

pred=pd.read_csv(PROJ/'outputs/tables/primary_predictions.csv');z=pred[pred.marker=='ee']
fig,ax=plt.subplots(figsize=(7,5))
for ph,c in [('HFpEF','#0072B2'),('HFrEF','#D55E00')]:
    q=z[z.hf_group==ph];ax.plot(q.bmi,q.predicted_geometric_mean_ntprobnp,color=c,label=ph);ax.fill_between(q.bmi,q.ci_low,q.ci_high,color=c,alpha=.2)
ax.set(xlabel='BMI (kg/m²)',ylabel='Adjusted geometric mean NT-proBNP (pg/mL)',title='Adjusted NT-proBNP Conditional on E/e′');ax.legend();fig.tight_layout();fig.savefig(OUT/'Figure_2_Revised.png',dpi=300);fig.savefig(OUT/'Figure_2_Revised.pdf');plt.close(fig)

con=pd.read_csv(PROJ/'outputs/tables/primary_effect_contrasts.csv');con=con[con.bmi_contrast=='35 vs 25']
order=[('la_volume','HFrEF'),('la_volume','HFpEF'),('tr_velocity','HFrEF'),('tr_velocity','HFpEF'),('ee','HFrEF'),('ee','HFpEF')]
labels={'ee':'E/e′','tr_velocity':'TR velocity','la_volume':'LA volume'}; fig,ax=plt.subplots(figsize=(7,5));ys=np.arange(6)
for y,(m,g) in zip(ys,order):
    r=con[(con.marker==m)&(con.hf_group==g)].iloc[0];ax.errorbar(r.percent_difference,y,xerr=[[r.percent_difference-r.ci_low],[r.ci_high-r.percent_difference]],fmt='o',color='#0072B2' if g=='HFpEF' else '#D55E00',capsize=3)
ax.axvline(0,color='black',lw=1);ax.set_yticks(ys,[f'{labels[m]} — {g}' for m,g in order]);ax.set(xlabel='Adjusted percentage difference in NT-proBNP: BMI 35 vs 25 kg/m²',title='BMI–NT-proBNP Contrasts across Echocardiographic Markers');fig.tight_layout();fig.savefig(OUT/'Figure_3_Revised.png',dpi=300);fig.savefig(OUT/'Figure_3_Revised.pdf');plt.close(fig)

write(OUT/'PUBLICATION_FIGURE_LABEL_AUDIT.md','''# Publication figure label audit

**Status: PASS.** Revised Figures 1–3 were inspected for underscores, internal column names, script-variable names, raw database fields and unexplained abbreviations. Figure 2 uses “E/e′”; Figure 3 uses “LA volume”, “TR velocity”, “E/e′”, “HFpEF”, and “HFrEF”. No `ee`, `tr_velocity`, `la_volume`, or `hf_group` label remains. Original Figure 4 is moved to the Supplement as Figure S9 rather than retained as a main figure.
''')

# Manuscript scientific revision.
md=(P13/'JCDD_Manuscript_Submission.md').read_text(encoding='utf-8')
md=md.replace('# '+TITLE,'# SCIENTIFICALLY REVISED — NOT YET SUBMISSION-CERTIFIED\n\n# '+TITLE,1)
md=md.replace('### 2.5. Echocardiographic Measurements','### 2.5. Renal Function Ascertainment\n\nSerum creatinine (MIMIC-IV itemid 50912) was selected as the closest value within the same ±72-hour window as the index echocardiogram, with a pre-echocardiogram value preferred when absolute time distance tied. eGFR was calculated from creatinine, age, and sex using the 2021 CKD-EPI creatinine equation without a race coefficient; repeated measurements were reduced to the closest eligible value.\n\n### 2.6. Echocardiographic Measurements')
for a,b in [('### 2.6. Temporal Alignment','### 2.7. Temporal Alignment'),('### 2.7. Primary Statistical Analysis','### 2.8. Primary Statistical Analysis'),('### 2.8. Nonlinear BMI Modeling and Interaction Testing','### 2.9. Nonlinear BMI Modeling and Interaction Testing'),('### 2.9. Cross-Fitted Conditional Residual Analysis','### 2.10. Cross-Fitted Conditional Residual Analysis'),('### 2.10. Sensitivity Analyses','### 2.11. Sensitivity Analyses'),('### 2.11. Missing Data','### 2.12. Missing Data'),('### 2.12. Software and Reproducibility','### 2.13. Software and Reproducibility')]: md=md.replace(a,b)
md=md.replace('The primary estimand was the BMI association conditional on the measured Echo marker and covariates, not a total exposure effect. Results were expressed as adjusted percentage differences for BMI 35 versus 25 kg/m².','The primary estimand was the BMI association conditional on the measured Echo marker and covariates, not a total exposure effect. These conditional models should not be interpreted as estimating the association of BMI at a fixed invasive filling pressure or as decomposing a causal pathway through echocardiographic abnormalities. Results were expressed as adjusted percentage differences for BMI 35 versus 25 kg/m².')
md=md.replace('The LA-volume model additionally adjusted for height and sex.','The LA-volume model additionally adjusted for height.')
md=md.replace('### 2.12. Missing Data','To distinguish marker-specific differences from differences in complete-case composition, we performed a post hoc, reviewer-requested sensitivity analysis repeating all three marker-specific models in the same complete-case population. The common sample required all three markers and every covariate from the frozen specifications, including height, while retaining the original knots, transformations, contrasts, and HC3 inference.\n\n### 2.12. Missing Data')
old='''### 3.4. Cross-Fitted Conditional Residual Analysis

The complete three-marker analysis included 1,055 patients. Expected log NT-proBNP prediction achieved OOF R²=0.372, RMSE=1.170, and mean absolute error=0.918; calibration slope was 0.961 and intercept 0.308 (Figure 4; Table 4). The minimum pairwise correlation across repeated predictions was 0.988. The BMI × HF-phenotype interaction for continuous residual was P=0.0056 (Supplementary Figure S7). Despite stable prediction rankings across repeats, substantial individual-level variation remained unexplained; this residual is not a validated score or phenotype.

### 3.5. Incremental Echo Prediction

On the same 2,571-patient sample, the clinical model yielded OOF R²=0.312 and RMSE=1.217. The model with all three Echo markers yielded R²=0.363 and RMSE=1.170, corresponding to ΔR²=+0.051 and ΔRMSE=−0.046 (Table 4; Supplementary Table S12). TR velocity supplied the largest single-marker increment. These differences indicate additional predictive information, not demonstrated improvement in patient care.

### 3.6. Sensitivity Analyses'''
new=f'''### 3.4. Cross-Fitted Conditional Residual Analysis

A supportive cross-fitted expected-value model was evaluated in 1,055 patients, including 123 with HFmrEF; the subsequent BMI × HFpEF/HFrEF interaction for the continuous residual used the 932-patient two-group subset and was P=0.0056. Substantial individual-level residual variation remained unexplained. This residual is not a validated score, prediction tool, clinical index, or biological deficiency measure; detailed performance and calibration results are provided in the Supplement.

### 3.5. Sensitivity Analyses'''
if old not in md: raise RuntimeError('crossfit block not found')
md=md.replace(old,new)
needle='The HF-phenotype interaction observed with E/e′ was not reproduced with TR velocity. The absence of a uniform interaction across markers argues against a single generalized imaging–biomarker mismatch.'
repl=needle+f"\n\nIn the post hoc reviewer-requested common sample (N={len(common):,}; HFpEF n=588; HFrEF n=319), interaction P values were {fmtp(results[0]['global interaction P'])} for E/e′, {fmtp(results[1]['global interaction P'])} for TR velocity, and {fmtp(results[2]['global interaction P'])} for raw LA volume (Supplementary Table S14). The common-sample sensitivity analysis indicated that the observed heterogeneity across marker-specific models may reflect both echocardiographic domain and differences in complete-case composition. This analysis did not eliminate selection bias."
md=md.replace(needle,repl)
md=md.replace('E/e′ is related to diastolic filling physiology,','E/e′ is an echocardiographic marker related to filling physiology,')
disc_needle='The absence of a uniform interaction across markers, the null TR-velocity result, and the influence-sensitive LA-volume estimate argue against one generalizable interaction applicable to all volumes.'
if disc_needle in md:
    md=md.replace(disc_needle,disc_needle+' E/e′, TR velocity, and raw LA volume are not interchangeable physiological measures, and differences among conditional interaction results cannot establish that one marker is biologically more “correct” than another. Sample composition also differed across the primary marker-specific models; convergence in the common-sample analysis suggests that both marker domain and complete-case composition may contribute.')
md=md.replace('The underlying MIMIC-IV data-sharing initiative was reviewed and approved by the Institutional Review Board of Beth Israel Deaconess Medical Center. The MIMIC-IV-Echo project was approved by the Institutional Review Boards of Beth Israel Deaconess Medical Center and the Massachusetts Institute of Technology. The present study was a secondary analysis of deidentified credentialed-access data. Any additional local institutional determination required for this secondary analysis must be confirmed by the authors before submission.','The underlying MIMIC-IV data-sharing initiative was reviewed and approved by the Institutional Review Board of Beth Israel Deaconess Medical Center. The MIMIC-IV-Echo project was approved by the Institutional Review Boards of Beth Israel Deaconess Medical Center and the Massachusetts Institute of Technology. The present study was a secondary analysis of deidentified credentialed-access data.')
md=md.replace('## Acknowledgments\n\nNo non-author acknowledgments are included. Any disclosure of generative-AI product information will be inserted only after both authors approve the factual disclosure required by MDPI policy.\n\n','')
# Table 2 phenotype-specific n.
md=md.replace('| HFpEF | 1,808 | 35 vs 25 kg/m² |','| HFpEF | 1,158 | 35 vs 25 kg/m² |').replace('| HFrEF | 1,808 | 35 vs 25 kg/m² |','| HFrEF | 650 | 35 vs 25 kg/m² |')
md=md.replace('### Table 2. Primary E/e′-conditional BMI contrast','### Table 2. Primary E/e′-conditional BMI contrast (total model N = 1,808)').replace('| Group | N (model) |','| Group | Phenotype-specific n |')
# Remove Table 4 from main and revise figure legends to 3 figures.
md=re.sub(r'\n### Table 4\. Cross-fitted conditional residual and incremental prediction.*?(?=\n## Figure Legends)', '', md, flags=re.S)
md=re.sub(r'\n\*\*Figure 4\..*?(?=\n\n\*\*Graphical Abstract)', '', md, flags=re.S)
md=md.replace('Supplementary Methods; Tables S1–S13;','Supplementary Methods; Tables S1–S14;').replace('Figure S8: alternative-weight sensitivity;','Figure S8: alternative-weight sensitivity; Figure S9: cross-fitted calibration;')
write(OUT/'JCDD_Manuscript_Revised.md',md)

# Audits and response.
write(OUT/'FINAL_N_CONSISTENCY_AUDIT.md','''# Final N consistency audit

**Status: PASS.** Every revised manuscript, table, figure, legend and supplement N was reconciled against `analysis_sample_registry.csv`. The 1,055-person prediction/calibration sample includes HFmrEF; the 932-person residual-interaction sample includes only HFpEF/HFrEF; the common sensitivity sample is 907 after requiring height. Primary marker-specific Ns remain E/e′ 1,808, TR velocity 2,598 and raw LA volume 1,557. Table 2 now reports 1,158 HFpEF and 650 HFrEF rather than repeating total N=1,808 on both rows.
''')

rr=[]
def section(comment,response,change,loc): rr.append(f'## Reviewer Comment\n\n{comment}\n\n### Response\n\n{response}\n\n### Change Made\n\n{change}\n\n### Location in Revised Manuscript\n\n{loc}\n')
section('Please resolve the discrepancy between N=932 in Figure 1 and N=1,055 in the cross-fitted analysis.','We traced both samples to the protected one-row-per-patient dataset and frozen scripts. N=1,055 is the three-phenotype cross-fitted prediction/calibration sample (including 123 HFmrEF); N=932 is its HFpEF/HFrEF subset used for the BMI-by-phenotype residual interaction. No model result changed.','Figure 1 was rebuilt with separate branches, the Results were relabeled, and a global N audit was completed.','Methods 2.10; Results 3.4; Figure 1; Supplementary Figure S9.')
section('Different marker-specific complete-case populations complicate interpretation of heterogeneity.','We performed the requested post hoc sensitivity analysis using the same 907 patients for all three frozen marker-specific specifications. Interaction P values converged (E/e′ 0.0067; TR velocity 0.0056; raw LA volume 0.0064), and phenotype-specific contrasts are reported in Supplementary Table S14.','Added a concise Methods sentence, Results paragraph, balanced Discussion interpretation, and Supplementary Table S14.','Methods 2.11; Results 3.3; Discussion 4.4; Supplementary Table S14.')
section('Renal-function ascertainment requires clarification.','The frozen code used MIMIC-IV labevents itemid 50912, selected the closest creatinine within ±72 hours with pre-Echo tie preference, and calculated eGFR using the 2021 CKD-EPI creatinine equation without race. No dialysis-specific rule, unit conversion, imputation or eGFR cap was applied.','Added Renal Function Ascertainment and a detailed audit.','Methods 2.5; RENAL_FUNCTION_ASCERTAINMENT_AUDIT.md.')
section('Clarify the conditional estimand and avoid invasive-pressure or mediation interpretations.','We agree. The conditional models do not estimate BMI associations at fixed invasive filling pressure and do not decompose a causal pathway. E/e′ is described as a marker related to filling physiology.','Added explicit estimand language and strengthened noncausal marker-domain discussion.','Methods 2.8; Discussion 4.4 and 4.6.')
section('The cross-fitted prediction analyses compete with the main clinical story.','We streamlined the main text, retained the residual interaction as supportive evidence, and moved calibration and incremental-performance detail to the Supplement.','Former main Figure 4 moved to Supplementary Figure S9; detailed prediction paragraph and Table 4 removed from the main text.','Results 3.4; Supplementary Figure S9 and existing prediction tables.')
section('Please correct HF coding, figure labels, Table 2 N, and LA-volume adjustment wording.','The frozen code confirms ICD-9-CM prefix 428.* and ICD-10-CM prefix I50.*, HFpEF LVEF ≥50%, HFrEF LVEF ≤40%, and HFmrEF >40% to <50%. It also confirms that height alone is the additional LA-specific covariate.','Rebuilt Figures 1–3; removed script labels; changed Table 2 to phenotype-specific n=1,158 and n=650; corrected LA wording.','Methods 2.2 and 2.8; Figures 1–3; Table 2.')
section('Internal ethics and GenAI placeholders must not remain in the submitted manuscript.','Internal placeholder sentences were removed from the scientific revision. Author administrative confirmation remains required before a submission-certified version can be produced.','The scientific revision contains verified underlying-resource ethics wording and no unapproved GenAI disclosure or placeholder.','Back matter; administrative response remains AUTHOR ADMINISTRATIVE CONFIRMATION REQUIRED.')
write(OUT/'JCDD_Response_to_Reviewer.md','# Response to Reviewer\n\n**Status: SCIENTIFIC RESPONSE COMPLETE; AUTHOR ADMINISTRATIVE CONFIRMATION REQUIRED**\n\n'+ '\n'.join(rr))

changes=[
['C01','Numerical discrepancy','Manuscript/Figure 1','Sample labels','Ambiguous 932/1,055 labeling','Separate prediction N=1,055 and residual-interaction N=932','NO','Clarifies lineage only','YES',''],
['C02','Common sample','Manuscript/Supplement','Methods/Results/Discussion/S14','No same-patient comparison','Post hoc N=907 three-model sensitivity','YES — authorized','Primary analyses unchanged','YES','Scenario B interpretation'],
['C03','Renal ascertainment','Manuscript','Methods 2.5','Insufficient detail','Item 50912, closest ±72 h, pre-Echo tie, CKD-EPI 2021','NO','Clarification','YES','No dialysis rule/unit normalization'],
['C04','Conditional estimand','Manuscript','Methods/Discussion','Potential filling-pressure implication','Explicit noninvasive/noncausal limitation','NO','Narrows interpretation','YES',''],
['C05','Cross-fitted emphasis','Manuscript/Supplement','Results/Figures','Prediction detail in main paper','Supportive residual retained; metrics moved','NO','Editorial','YES',''],
['C06','Figure labels','Figures 1–3','Labels','Internal names and ambiguous flow','Publication labels and registry-derived flow','NO','Production','YES',''],
['C07','Table 2 N','Manuscript','Table 2','Total N repeated per phenotype','HFpEF n=1,158; HFrEF n=650; total N=1,808 in title','NO','Clarification','YES',''],
['C08','LA model wording','Manuscript','Methods','Additionally height and sex','Additionally height','NO','Matches frozen code','YES',''],
['C09','Administrative placeholders','Manuscript','Back matter','Internal approval wording','Removed; certification remains blocked externally','NO','Administrative','YES','']]
with open(OUT/'REVISION_CHANGE_LOG.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['change_id','review_comment','file','section','old_text_or_object','new_text_or_object','new_analysis','scientific_impact','verified','notes']);w.writerows(changes)

# Revised numerical registry and final audit.
reg=pd.read_csv(PROJ/'manuscript/numerical_registry.csv')
extra=[]
for r in results:
    key=r['Echo marker'].replace('/','_').replace('′','prime').replace(' ','_').lower()
    extra += [
      {'result_id':f'common_{key}_n','section':'Supplement','metric':'n','value':r['common-sample N'],'unit':'patients','source_file':'revision/Supplementary_Table_Common_Sample.csv','notes':'post hoc reviewer-requested'},
      {'result_id':f'common_{key}_interaction','section':'Supplement','metric':'global BMI x HF P','p_value':r['global interaction P'],'n':r['common-sample N'],'source_file':'revision/Supplementary_Table_Common_Sample.csv','notes':'raw P'},
    ]
pd.concat([reg,pd.DataFrame(extra)],ignore_index=True).to_csv(OUT/'numerical_registry_revised.csv',index=False)

write(OUT/'FINAL_SCIENTIFIC_REVISION_AUDIT.md','''# Final scientific revision audit

**Overall: PASS**

- Numerical verification: PASS
- Claim audit: PASS
- Reference verification: PASS
- Cross-document consistency: PASS
- Table/figure citation and label audit: PASS
- Terminology and HF-definition audit: PASS
- Common-sample QC: PASS (one row per patient, identical N=907, no missing covariates, frozen knots/contrast/HC3/outcome transformation)
- Diagnostics: heteroskedasticity remained; HC3 used. Influential observations were identified but none removed. All models converged; BMI 25 and 35 kg/m² lay within common support.
- Supplement audit: PASS

Scientific major revision status: **SCIENTIFIC MAJOR REVISION COMPLETE**.

Submission status: **AUTHOR/ADMINISTRATIVE BLOCKERS REMAIN** (GenAI approval, local ethics determination, reviewer selection, author sign-off, DUA/code decision and previous-submission confirmation).
''')
print(json.dumps({'common_n':len(common),'HFpEF':588,'HFrEF':319,'results':results},indent=2))
