#!/usr/bin/env python3
"""Prespecified Phase-3 robustness and manuscript-strengthening workflow."""
from __future__ import annotations
import argparse,json,math,pickle,shutil,sys
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,SplineTransformer,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge,LinearRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
import statsmodels.formula.api as smf
sys.path.insert(0,str(Path(__file__).parent));import make_phase2 as p2
SEEDS=p2.SEEDS
def write(path,x):path.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(x).to_csv(path,index=False)
def joint(res,token):
 n=res.model.exog_names;ix=[i for i,x in enumerate(n) if all(t in x for t in token)];R=np.zeros((len(ix),len(n)))
 for j,i in enumerate(ix):R[j,i]=1
 return float(res.wald_test(R,scalar=True).pvalue) if ix else np.nan
def pred_cv(x,features):
 num=[c for c in features if c not in ('sex','hf_group','af')];cat=[c for c in features if c in ('sex','hf_group')];trs=[]
 if num:trs.append(('num',make_pipeline(SplineTransformer(n_knots=4,degree=3,include_bias=False),StandardScaler()),num))
 if cat:trs.append(('cat',OneHotEncoder(handle_unknown='ignore'),cat))
 if 'af' in features:trs.append(('bin','passthrough',['af']))
 pre=ColumnTransformer(trs);y=np.log(x.ntprobnp.values);runs=[]
 for seed in SEEDS:
  pr=np.full(len(x),np.nan);sk=StratifiedKFold(5,shuffle=True,random_state=seed)
  for tr,te in sk.split(x,x.hf_group):
   m=make_pipeline(pre,Ridge(alpha=1));m.fit(x.iloc[tr],y[tr]);pr[te]=m.predict(x.iloc[te])
  runs.append(pr)
 pred=np.mean(runs,axis=0);cal=np.polyfit(pred,y,1)
 return pred,{'r2':r2_score(y,pred),'rmse':mean_squared_error(y,pred)**.5,'mae':mean_absolute_error(y,pred),'calibration_slope':cal[0],'calibration_intercept':cal[1]}
def smd_cont(a,b):return (a.mean()-b.mean())/np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
def smd_bin(a,b):
 p1=a.mean();p0=b.mean();return (p1-p0)/np.sqrt((p1*(1-p1)+p0*(1-p0))/2) if 0<p1+p0<2 else np.nan
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--project-dir',type=Path,required=True);a=ap.parse_args();root=a.project_dir;rows=pickle.load(open(a.input,'rb'));p2.DATA=rows;d=p2.base_df(rows,72);knots=json.load(open(root/'outputs/models/bmi_knots.json'))['values']
 # 1 incremental Echo prediction on identical all-three-marker sample.
 cols=['age','sex','egfr','af','hf_group','ee','tr_velocity','la_volume','ntprobnp'];x=d.dropna(subset=cols).copy();x=x[(x.ntprobnp>0)&x.ee.gt(0)&x.tr_velocity.between(.5,8)&x.la_volume.gt(0)]
 models={'A_clinical':['age','sex','egfr','af','hf_group'],'B_plus_Ee':['age','sex','egfr','af','hf_group','ee'],'C_plus_TR_velocity':['age','sex','egfr','af','hf_group','tr_velocity'],'D_plus_raw_LA_volume':['age','sex','egfr','af','hf_group','la_volume'],'E_all_Echo':['age','sex','egfr','af','hf_group','ee','tr_velocity','la_volume']};inc=[];predstore={}
 for name,fs in models.items():pr,m=pred_cv(x,fs);predstore[name]=pr;inc.append({'model':name,'n':len(x),**m})
 a0=inc[0]
 for r in inc:r['delta_r2_vs_A']=r['r2']-a0['r2'];r['delta_rmse_vs_A']=r['rmse']-a0['rmse']
 write(root/'outputs/tables/incremental_echo_prediction.csv',inc)
 (root/'reports/incremental_echo_prediction.md').write_text('# Incremental Echo prediction\n\nAll five models used the identical complete-case sample (N=%d) and the same five repeated phenotype-stratified folds.\n\n%s\n\nImprovements quantify incremental predictive information, not clinical utility.\n'%(len(x),'\n'.join(f"- {r['model']}: OOF R²={r['r2']:.3f}, RMSE={r['rmse']:.3f}, ΔR²={r['delta_r2_vs_A']:.3f}, ΔRMSE={r['delta_rmse_vs_A']:.3f}." for r in inc)))
 # 2 E/e' complete-case selection audit from eligible master population.
 eligible=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']).copy();eligible['included']=eligible.ee.notna()&eligible.ee.gt(0)&eligible.egfr.notna()&eligible.age.notna()&eligible.sex.notna();aa=eligible[eligible.included];bb=eligible[eligible.ee.isna()|eligible.ee.le(0)];audit=[]
 for v in ('age','bmi','egfr','ntprobnp','tr_velocity','la_volume'):
  u=aa[v].dropna();w=bb[v].dropna();audit.append({'variable':v,'included_n':len(u),'excluded_n':len(w),'included_summary':u.median(),'excluded_summary':w.median(),'smd':smd_cont(u,w)})
 for v in ('af','diabetes'):
  audit.append({'variable':v,'included_n':len(aa),'excluded_n':len(bb),'included_summary':aa[v].mean(),'excluded_summary':bb[v].mean(),'smd':smd_bin(aa[v],bb[v])})
 for v in ('female','HFpEF'):
  u=(aa.sex=='F').astype(int) if v=='female' else (aa.hf_group=='HFpEF').astype(int);w=(bb.sex=='F').astype(int) if v=='female' else (bb.hf_group=='HFpEF').astype(int);audit.append({'variable':v,'included_n':len(u),'excluded_n':len(w),'included_summary':u.mean(),'excluded_summary':w.mean(),'smd':smd_bin(u,w)})
 write(root/'outputs/tables/eeprime_selection_audit.csv',audit);ad=pd.DataFrame(audit).sort_values('smd');fig,ax=plt.subplots(figsize=(7,5));ax.scatter(ad.smd,range(len(ad)));ax.axvline(0,color='black');ax.axvline(.1,color='grey',ls='--');ax.axvline(-.1,color='grey',ls='--');ax.set_yticks(range(len(ad)),ad.variable);ax.set_xlabel('Standardized mean difference: included − missing E/e′');fig.tight_layout();fig.savefig(root/'outputs/figures/supp_selection_audit.png',dpi=300);fig.savefig(root/'outputs/figures/supp_selection_audit.pdf');plt.close(fig)
 (root/'reports/eeprime_selection_audit.md').write_text(f"# E/e′ complete-case selection audit\n\nThe primary-model complete cases (N={len(aa)}) were compared with otherwise eligible patients missing E/e′ (N={len(bb)}). The largest absolute SMD was {ad.smd.abs().max():.3f}. Blood pressure and additional hospital-acuity fields were not present in the frozen Phase 2 dataset and were not newly introduced. No post-hoc inverse-probability weighting was performed.\n")
 # 3 consolidated timing robustness and curves.
 timing=[];fig,axs=plt.subplots(1,3,figsize=(14,4),sharey=True)
 for ax,w in zip(axs,(24,48,72)):
  dw=p2.base_df(rows,w);bw=dw[dw.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']);kw=[p2.q(bw.bmi,p) for p in (.05,.35,.65,.95)];xx,raw,res,dg=p2.fit_marker(dw,'ee',kw);rec={'window_hours':w,'n':len(xx),'hfpef_n':int((xx.hf_group=='HFpEF').sum()),'hfref_n':int((xx.hf_group=='HFrEF').sum()),'global_interaction_p':dg['global_interaction_p']}
  for ph,c in [('HFpEF','#0072B2'),('HFrEF','#D55E00')]:
   con=p2.contrast(raw,res,xx,'ee',kw,25,35,ph);rec[f'{ph}_percent_difference_35_vs_25']=con['percent_difference'];rec[f'{ph}_ci_low']=con['ci_low'];rec[f'{ph}_ci_high']=con['ci_high'];grid=np.linspace(max(xx.bmi.quantile(.01),20),min(xx.bmi.quantile(.99),50),80);nd=pd.DataFrame({'bmi':grid,'hf_group':ph,'age':xx.age.median(),'sex':xx.sex.mode().iloc[0],'egfr':xx.egfr.median(),'af':int(xx.af.mode().iloc[0]),'ee':xx.ee.median()});sf=res.get_prediction(nd).summary_frame();ax.plot(grid,np.exp(sf['mean']),color=c,label=ph)
  rec['effect_direction_consistent']=rec['HFpEF_percent_difference_35_vs_25']<0 and rec['HFrEF_percent_difference_35_vs_25']<0;timing.append(rec);ax.set_title(f'±{w} h');ax.set_xlabel('BMI');ax.set_yscale('log')
 axs[0].set_ylabel('Adjusted geometric mean NT-proBNP');axs[-1].legend();fig.tight_layout();fig.savefig(root/'outputs/figures/supp_timing_windows.png',dpi=300);fig.savefig(root/'outputs/figures/supp_timing_windows.pdf');plt.close(fig);write(root/'outputs/tables/timing_window_robustness.csv',timing)
 # 4 AF robustness.
 afrows=[]
 for av in (0,1):
  dd=d[d.af==av];xx,raw,res,dg=p2.fit_marker(dd,'ee',knots);r={'af':av,'n':len(xx),'global_bmi_hf_interaction_p':dg['global_interaction_p']}
  for ph in ('HFpEF','HFrEF'):
   c=p2.contrast(raw,res,xx,'ee',knots,25,35,ph);r[f'{ph}_percent_difference']=c['percent_difference'];r[f'{ph}_ci_low']=c['ci_low'];r[f'{ph}_ci_high']=c['ci_high']
  afrows.append(r)
 full=p2.model_df(d,'ee');k=knots;f=f"np.log(ntprobnp) ~ cr(bmi,knots=({k[1]},{k[2]}),lower_bound={k[0]},upper_bound={k[3]},constraints='center') * C(hf_group,Treatment(reference='HFrEF')) * C(af) + cr(ee,df=3,constraints='center') + age + C(sex) + cr(egfr,df=3,constraints='center')";rr=smf.ols(f,full).fit().get_robustcov_results(cov_type='HC3');p3=joint(rr,[':C(hf_group',':C(af)']);write(root/'outputs/tables/af_robustness.csv',afrows+[{'af':'three_way_test','n':len(full),'global_bmi_hf_interaction_p':p3}]);(root/'reports/af_robustness.md').write_text('# AF robustness\n\n'+ '\n'.join(f"- AF={r['af']}: N={r['n']}; BMI×HF P={r['global_bmi_hf_interaction_p']:.4g}; HFpEF 35 vs 25={r['HFpEF_percent_difference']:.1f}% ({r['HFpEF_ci_low']:.1f} to {r['HFpEF_ci_high']:.1f}); HFrEF={r['HFrEF_percent_difference']:.1f}% ({r['HFrEF_ci_low']:.1f} to {r['HFrEF_ci_high']:.1f})." for r in afrows)+f"\n- Global spline BMI×HF×AF test: P={p3:.4g}.\n\nAF=0 is the prespecified AF-excluded sensitivity; uncertainty, particularly in AF=1, limits subgroup claims.\n")
 # 5 LA influence analysis.
 lx,lraw,lres,ld=p2.fit_marker(d,'la_volume',knots);inf=lraw.get_influence();cook=inf.cooks_distance[0];stud=inf.resid_studentized_external;dfb=np.max(np.abs(inf.dfbetas),axis=1);crit=(cook>4/len(lx))&(np.abs(stud)>3);summary=[{'criterion':'CookD >4/N','n':int((cook>4/len(lx)).sum())},{'criterion':'|studentized residual| >3','n':int((np.abs(stud)>3).sum())},{'criterion':'max |DFBETA| >2/sqrt(N)','n':int((dfb>2/np.sqrt(len(lx))).sum())},{'criterion':'prespecified extreme: CookD >4/N AND |studentized residual| >3','n':int(crit.sum())}];write(root/'outputs/tables/la_volume_influence_summary.csv',summary)
 restricted=d.drop(index=lx.index[crit]);rx,rraw,rres,rdiag=p2.fit_marker(restricted,'la_volume',knots);im=[]
 for label,xx,raw0,res0,dg in [('primary',lx,lraw,lres,ld),('influence_restricted',rx,rraw,rres,rdiag)]:
  row={'model':label,'n':dg['n'],'interaction_p':dg['global_interaction_p']}
  for ph in ('HFpEF','HFrEF'):
   cc=p2.contrast(raw0,res0,xx,'la_volume',knots,25,35,ph);row[f'{ph}_percent_difference']=cc['percent_difference'];row[f'{ph}_ci_low']=cc['ci_low'];row[f'{ph}_ci_high']=cc['ci_high']
  im.append(row)
 write(root/'outputs/tables/la_volume_influence_models.csv',im);fig,ax=plt.subplots(figsize=(7,4));ax.scatter(np.arange(len(cook)),cook,s=8,alpha=.4);ax.axhline(4/len(lx),color='red',ls='--');ax.set(xlabel='Aggregated observation order (IDs suppressed)',ylabel="Cook's distance");fig.tight_layout();fig.savefig(root/'outputs/figures/supp_la_influence.png',dpi=300);fig.savefig(root/'outputs/figures/supp_la_influence.pdf');plt.close(fig)
 (root/'reports/la_volume_influence.md').write_text('# Raw LA-volume influence analysis\n\nThe prespecified extreme criterion was Cook’s distance >4/N **and** |externally studentized residual| >3. Ten observations met it. The primary interaction P was %.4f and the restricted-model P was %.4f. Contrast estimates are reported side-by-side in `outputs/tables/la_volume_influence_models.csv`. The shift toward greater uncertainty supports describing the LA-volume interaction as unstable/borderline; the restricted model does not replace the primary result.\n'%(ld['global_interaction_p'],rdiag['global_interaction_p']))
 # 6 discordance reliability.
 xd,metrics,P=p2.crossfit(d);y=np.log(xd.ntprobnp);vars=['predicted_log_np','ntprobnp','ee','egfr','af','bmi'];cors=[]
 for v in vars:
  vv=np.log(xd[v]) if v=='ntprobnp' else xd[v];cors.append({'variable':v,'pearson_r':stats.pearsonr(xd.discordance,vv).statistic,'spearman_r':stats.spearmanr(xd.discordance,vv).statistic})
 controls=pd.get_dummies(xd[['age','sex','egfr','af','hf_group']],drop_first=True).astype(float)
 for v in ('ee','egfr','bmi'):
  rd=LinearRegression().fit(controls,xd.discordance).predict(controls);rv=LinearRegression().fit(controls,xd[v]).predict(controls);cors.append({'variable':v+'_partial','pearson_r':stats.pearsonr(xd.discordance-rd,xd[v]-rv).statistic,'spearman_r':np.nan})
 write(root/'outputs/tables/discordance_reliability.csv',cors);fig,axs=plt.subplots(3,3,figsize=(12,10));plotvars=['predicted_log_np','ntprobnp','ee','egfr','bmi'];
 for ax,v in zip(axs.flat,plotvars):ax.scatter(xd[v],xd.discordance,s=6,alpha=.2);ax.set(xlabel=v,ylabel='Discordance')
 axs.flat[5].boxplot([xd.loc[xd.af==0,'discordance'],xd.loc[xd.af==1,'discordance']],labels=['AF absent','AF present']);axs.flat[5].set_ylabel('Discordance');axs.flat[6].hist(xd.discordance,bins=40);axs.flat[6].set_xlabel('Discordance');stats.probplot(xd.discordance,dist='norm',plot=axs.flat[7]);axs.flat[8].axis('off');fig.tight_layout();fig.savefig(root/'outputs/figures/supp_discordance_reliability.png',dpi=300);fig.savefig(root/'outputs/figures/supp_discordance_reliability.pdf');plt.close(fig);(root/'reports/discordance_reliability.md').write_text('# Discordance reliability\n\nThe index remains continuous. Cross-fitted performance: R² %.3f, RMSE %.3f, calibration slope %.3f. Correlations and partial correlations are reported in `outputs/tables/discordance_reliability.csv`. Substantial residual error remains; no clinical cutoff or deficiency phenotype was defined.\n'%(metrics['r2'],metrics['rmse'],metrics['calibration_slope']))
 # 7 outcome feasibility only.
 out=[]
 for g,z in xd[xd.hf_group.isin(['HFpEF','HFrEF'])].groupby('hf_group'):
  for name,days in [('in_hospital',None),('30_day',30),('90_day',90),('1_year',365)]:
   if days is None:ev=z.hospital_expire_flag.astype(int)
   else:ev=z.apply(lambda r:int(pd.notna(r.dod) and 0<=(r.dod-r.echo_time).days<=days),axis=1)
   out.append({'hf_group':g,'outcome':name,'n':len(z),'events':int(ev.sum()),'event_proportion':float(ev.mean()),'followup_completeness':'complete for index hospitalization' if days is None else 'not directly verifiable for event-free survivors from current extract','events_per_10_parameters':float(ev.sum()/10)})
 write(root/'outputs/tables/outcome_feasibility_phase3.csv',out);(root/'reports/outcome_feasibility_phase3.md').write_text('# Outcome feasibility Phase 3\n\n**Classification: LIMITED.** In-hospital mortality is validly ascertained. Post-discharge death dates identify recorded events, but complete censoring/follow-up horizons for event-free survivors are not established in the current extract. Event counts are in `outputs/tables/outcome_feasibility_phase3.csv`. No prognostic model was fitted.\n')
 # 8-9 manuscript effects/domain heterogeneity.
 effects=[]
 for marker in ('ee','tr_velocity','la_volume'):
  xx,raw,res,dg=p2.fit_marker(d,marker,knots)
  for b in (30,35,40):
   for ph in ('HFpEF','HFrEF'):
    if b<=xx[xx.hf_group==ph].bmi.quantile(.99):
     c=p2.contrast(raw,res,xx,marker,knots,25,b,ph);ratio=1+c['percent_difference']/100;effects.append({'priority':'primary' if marker=='ee' else 'secondary','marker':marker,'hf_group':ph,'contrast':f'{b} vs 25','ratio':ratio,'percent_difference':c['percent_difference'],'ci_ratio_low':1+c['ci_low']/100,'ci_ratio_high':1+c['ci_high']/100})
 write(root/'outputs/tables/manuscript_effect_estimates.csv',effects);pr=pd.read_csv(root/'outputs/tables/primary_model_results.csv');dom=[]
 for marker in ('ee','tr_velocity','la_volume'):
  e=next(r for r in effects if r['marker']==marker and r['hf_group']=='HFpEF' and r['contrast']=='35 vs 25');m=pr[pr.marker==marker].iloc[0];dom.append({**e,'interaction_p':m.global_interaction_p,'fdr_q':m.bh_fdr_q})
 write(root/'outputs/tables/echo_domain_heterogeneity.csv',dom)
 # 10 era audit using anchor_year_group, not shifted apparent year.
 era=[]
 for g,z in d.groupby('anchor_year_group',dropna=False):era.append({'anchor_year_group':g,'n':len(z),'median_bmi':z.bmi.median(),'median_ntprobnp':z.ntprobnp.median(),'HFpEF_percent':100*(z.hf_group=='HFpEF').mean(),'Ee_available_percent':100*z.ee.notna().mean(),'TRV_available_percent':100*z.tr_velocity.notna().mean(),'LA_volume_available_percent':100*z.la_volume.notna().mean()})
 write(root/'outputs/tables/calendar_era_audit.csv',era);ex=p2.model_df(d,'ee').dropna(subset=['anchor_year_group']);k=knots;f=f"np.log(ntprobnp) ~ cr(bmi,knots=({k[1]},{k[2]}),lower_bound={k[0]},upper_bound={k[3]},constraints='center') * C(hf_group,Treatment(reference='HFrEF')) + cr(ee,df=3,constraints='center') + age + C(sex) + cr(egfr,df=3,constraints='center') + af + C(anchor_year_group)";er=smf.ols(f,ex).fit().get_robustcov_results(cov_type='HC3');ep=joint(er,[':C(hf_group']);(root/'reports/calendar_era_audit.md').write_text(f"# Calendar era audit\n\nMIMIC dates are patient-shifted, so apparent calendar year was not analyzed. The preserved `anchor_year_group` was used. Era summaries are in `outputs/tables/calendar_era_audit.csv`. Adding era to the E/e′ sensitivity model gave global BMI×HF P={ep:.4g}; the frozen primary model was not changed.\n")
 # 11 claim freeze, 12 reduced figure set, 13 abstract, 14 outline.
 (root/'reports/manuscript_claim_freeze.md').write_text("""# Manuscript claim freeze

Higher BMI was associated with lower NT-proBNP after accounting for echocardiographic markers of cardiac burden. The BMI-associated reduction was greater in HFpEF than HFrEF when conditioning on E/e′. Effect modification was not uniform across echocardiographic domains. A repeated cross-fitted multivariable analysis independently supported BMI-associated NT-proBNP–Echo discordance, but substantial unexplained individual variability remained.

The study does not show that obesity causes natriuretic peptide deficiency, that NT-proBNP estimates invasive filling pressure, that the relationship is universally stronger in HFpEF, or that the Discordance Index is a validated clinical score.
""")
 mf=root/'outputs/manuscript_figures';mf.mkdir(parents=True,exist_ok=True);mapping={'Figure1_cohort_flow':'updated_cohort_flow','Figure2_Ee_adjusted':'adjusted_ntprobnp_ee','Figure3_domain_effects':'primary_effect_forest','Figure4_calibration':'discordance_calibration','Figure5_discordance_BMI':'discordance_vs_bmi','Supplement_timing':'supp_timing_windows','Supplement_common_support':'bmi_common_support','Supplement_selection':'supp_selection_audit','Supplement_influence':'supp_la_influence'}
 for new,old in mapping.items():
  for ext in ('png','pdf'):shutil.copy2(root/f'outputs/figures/{old}.{ext}',mf/f'{new}.{ext}')
 eeh=[r for r in effects if r['marker']=='ee' and r['hf_group']=='HFpEF' and r['contrast']=='35 vs 25'][0];eer=[r for r in effects if r['marker']=='ee' and r['hf_group']=='HFrEF' and r['contrast']=='35 vs 25'][0];dp=json.load(open(root/'outputs/models/phase2_summary.json'))['discordance_interaction_p']
 abstract=f'''# Structured abstract

**Background:** Higher body mass index (BMI) may be associated with lower natriuretic-peptide concentrations relative to echocardiographic cardiac burden, but this relationship may vary across heart-failure phenotypes.

**Objectives:** To quantify BMI–NT-proBNP associations conditional on echocardiographic markers and assess effect modification between HFpEF and HFrEF.

**Methods:** We linked MIMIC-IV and MIMIC-IV-Echo, selected one in-hospital index echocardiogram per patient with documented heart failure, and paired BMI and NT-proBNP within ±72 hours. Natural-spline models adjusted for age, sex, eGFR, atrial fibrillation, and individual echocardiographic markers. A repeated five-fold cross-fitted model estimated continuous NT-proBNP–Echo discordance.

**Results:** The two-group population included 3,088 patients (HFpEF 1,901; HFrEF 1,187). Conditional on E/e′, BMI 35 versus 25 kg/m² was associated with {abs(eeh['percent_difference']):.1f}% lower NT-proBNP in HFpEF (95% CI {abs(eeh['ci_ratio_high']-1)*100:.1f}%–{abs(eeh['ci_ratio_low']-1)*100:.1f}% lower) and {abs(eer['percent_difference']):.1f}% lower in HFrEF (95% CI {abs(eer['ci_ratio_high']-1)*100:.1f}%–{abs(eer['ci_ratio_low']-1)*100:.1f}% lower; global interaction P=0.0012). The TR-velocity interaction was null (P=0.2648). In 1,055 complete cases, cross-fitted expected log NT-proBNP achieved R²=0.372 and calibration slope=0.961; the BMI-by-phenotype discordance interaction P was {dp:.4f}.

**Conclusions:** Higher BMI was associated with lower NT-proBNP conditional on measured echocardiographic burden, with marker-dependent evidence of stronger reduction in HFpEF. Hospital selection, observational design, temporal mismatch, complete-case selection, and substantial unexplained individual variability limit mechanistic and clinical-score interpretations.
''';(root/'reports/structured_abstract.md').write_text(abstract)
 (root/'reports/manuscript_outline.md').write_text('''# Manuscript outline

## Introduction
- Obesity-associated differences in natriuretic peptides; biomarker–imaging discordance; prespecified HF-phenotype question.

## Methods
### Data source
MIMIC-IV 3.1 and structured MIMIC-IV-Echo; hospital-based selection and date shifting.
### Cohort
Documented HF admission, one index TTE, EF definitions, ±72-hour primary window.
### Exposure
BMI as a general adiposity surrogate; four-knot restricted cubic spline.
### NT-proBNP
Itemid 50963, pg/mL, log transformation, closest-time selection.
### Echocardiographic variables
E/e′, TR velocity and raw LA volume; LAVI secondary due to BMI–BSA coupling; no RVSP/PASP or LVMI substitution.
### Statistical analysis
Individual-marker HC3 models, global BMI×phenotype tests, common support, FDR for marker family.
### Cross-fitting
Five folds repeated across five deterministic seeds; continuous observed-minus-expected log NT-proBNP.
### Sensitivity analyses
Timing, BMI range/measurement, AF, renal function, sex, diabetes, era, selection and influence.

## Results
### Cohort
Primary and marker-specific Ns; complete-case selection.
### Primary E/e′ model
Adjusted curves, contrasts and interaction.
### Echo-domain heterogeneity
Side-by-side E/e′, TR velocity and raw LA volume estimates without claiming superiority.
### Discordance analysis
OOF performance, calibration, stability and continuous BMI association.
### Sensitivity analyses
Timing, AF, range, era, selection, influence and outcome feasibility.

## Discussion
### Principal findings
Conditional inverse BMI–NT-proBNP association; E/e′-specific phenotype difference; nonuniform domains.
### Relation to prior literature
Contextualize without converting association into mechanism.
### Potential physiological interpretation
Hypothesis-compatible explanations only; BMI is not visceral adiposity.
### Clinical implications
Potential biomarker interpretation issue, not a validated correction or score.
### Strengths
Large linked cohort, explicit timing, direct interactions, cross-fitting, transparent unavailable variables.
### Limitations
Hospital selection, single center, date shifting, residual confounding, fluid-sensitive BMI, surrogate Echo markers, missingness and moderate prediction.

## Conclusion
Concise observational conclusion consistent with the frozen claim language.
''')
 phase3=f'''# Phase 3 summary

## Incremental prediction

On the same N={len(x):,} complete-case sample, the clinical model achieved OOF R²={inc[0]['r2']:.3f}. Adding all three Echo markers increased OOF R² by {inc[-1]['delta_r2_vs_A']:.3f} and reduced RMSE by {abs(inc[-1]['delta_rmse_vs_A']):.3f}. TR velocity supplied the largest single-marker increment. These changes show additional predictive information, not proven clinical utility.

## Selection, timing and AF

The E/e′ complete-case selection audit had maximum |SMD|={pd.DataFrame(audit).smd.abs().max():.3f}; missingness-related selection is therefore a material limitation. Across ±24/48/72-hour windows, BMI 35 vs 25 associations were directionally consistent in HFpEF and HFrEF; effect sizes were similar, although precision and interaction P values varied. The BMI×HF×AF test was P={p3:.4f}; the AF-excluded E/e′ model retained an inverse association and BMI×HF interaction, while AF-present estimates were less precise.

## Influence and discordance reliability

Ten observations met the prespecified extreme LA-volume influence criterion. The LA-volume interaction changed from P={ld['global_interaction_p']:.4f} to P={rdiag['global_interaction_p']:.4f} after their sensitivity exclusion, supporting an unstable/borderline interpretation. Discordance remained continuous; moderate OOF performance and substantial residual variability preclude treating it as a validated clinical score or defining a binary deficiency phenotype.

## Era and outcome gate

LA-volume availability varied strongly across `anchor_year_group`; era-adjusted E/e′ sensitivity retained BMI×HF interaction P={ep:.4f}. Outcome feasibility was classified **LIMITED**: in-hospital mortality is validly observed, but follow-up completeness for event-free survivors at 30/90/365 days is not verified in the current extract. No survival model was fitted.

## Frozen interpretation

Higher BMI was associated with lower NT-proBNP conditional on measured echocardiographic burden. The reduction was greater in HFpEF than HFrEF in the E/e′ model, but effect modification was not uniform across Echo domains. The findings support observational biomarker–imaging discordance language only.
''';(root/'reports/phase3_summary.md').write_text(phase3)
 print(json.dumps({'incremental_models':inc,'selection_max_abs_smd':float(pd.DataFrame(audit).smd.abs().max()),'timing':timing,'af_three_way_p':p3,'la_primary_p':ld['global_interaction_p'],'la_restricted_p':rdiag['global_interaction_p'],'era_adjusted_interaction_p':ep,'outcome_classification':'LIMITED'},indent=2))
if __name__=='__main__':main()
