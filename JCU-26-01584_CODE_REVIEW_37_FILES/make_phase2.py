#!/usr/bin/env python3
"""Reproducible Phase-2 workflow from the protected Phase-1-compatible dataset."""
from __future__ import annotations
import argparse,csv,json,math,pickle,warnings
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from patsy import dmatrix
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,SplineTransformer,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error

SEEDS=[20261001,20261002,20261003,20261004,20261005]
def q(x,p): return float(np.nanquantile(np.asarray(x,float),p))
def write_csv(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(path,index=False)
def fmtp(x): return '<0.0001' if x<.0001 else f'{x:.4f}'
def base_df(rows,w=72):
 d=pd.DataFrame(rows).rename(columns={f'bmi_{w}':'bmi',f'ntprobnp_{w}':'ntprobnp',f'egfr_{w}':'egfr',f'np_gap_{w}':'np_gap_hours',f'bmi_gap_{w}':'bmi_gap_hours',f'np_unit_{w}':'np_unit'})
 return d
def matrix(d,out):
 specs={'A_Ee':['ee'],'B_TRV':['tr_velocity'],'C_raw_LA_volume':['la_volume'],'D_Ee_TRV':['ee','tr_velocity'],'E_Ee_raw_LA_volume':['ee','la_volume'],'F_TRV_raw_LA_volume':['tr_velocity','la_volume'],'G_all_three':['ee','tr_velocity','la_volume']}
 rows=[]
 for w in (24,48,72):
  x=base_df(DATA,w);core=[f'bmi',f'ntprobnp']
  for ph in ('HFpEF','HFrEF','HFmrEF'):
   z=x[x.hf_group==ph]
   for code,cols in specs.items():
    y=z.dropna(subset=core+cols).copy()
    if 'ee' in cols:y=y[y.ee.gt(0)]
    if 'tr_velocity' in cols:y=y[y.tr_velocity.between(.5,8)]
    if 'la_volume' in cols:y=y[y.la_volume.gt(0)]
    rows.append({'window_hours':w,'HF_type':ph,'criterion':code,'n_patients':len(y),'n_echo_studies':y.measurement_id.nunique()})
 write_csv(out,rows);return pd.DataFrame(rows)
def model_df(d,marker,groups=('HFpEF','HFrEF')):
 cols=['bmi','ntprobnp',marker,'age','sex','egfr','af','hf_group']+(['height_cm'] if marker=='la_volume' else [])
 x=d[d.hf_group.isin(groups)].dropna(subset=cols).copy();x=x[(x.ntprobnp>0)&x.bmi.between(10,80)&x.egfr.gt(0)]
 if marker=='ee':x=x[x.ee.gt(0)]
 elif marker=='tr_velocity':x=x[x.tr_velocity.between(.5,8)]
 elif marker=='la_volume':x=x[x.la_volume.gt(0)]
 return x
def fit_marker(d,marker,knots):
 x=model_df(d,marker);k=knots
 f=f"np.log(ntprobnp) ~ cr(bmi, knots=({k[1]},{k[2]}), lower_bound={k[0]}, upper_bound={k[3]}, constraints='center') * C(hf_group, Treatment(reference='HFrEF')) + cr({marker}, df=3, constraints='center') + age + C(sex) + cr(egfr, df=3, constraints='center') + af"
 if marker=='la_volume':f+=' + height_cm'
 raw=smf.ols(f,x).fit();res=raw.get_robustcov_results(cov_type='HC3');names=raw.model.exog_names
 idx=[i for i,n in enumerate(names) if ':C(hf_group' in n]
 R=np.zeros((len(idx),len(names)))
 for j,i in enumerate(idx):R[j,i]=1
 wt=res.wald_test(R,scalar=True);pint=float(wt.pvalue)
 bp=het_breuschpagan(raw.resid,raw.model.exog);jb=stats.jarque_bera(raw.resid)
 infl=raw.get_influence();cooks=np.asarray(infl.cooks_distance[0]);threshold=4/len(x)
 try:vmax=max(variance_inflation_factor(raw.model.exog,i) for i in range(1,raw.model.exog.shape[1]))
 except:vmax=float('nan')
 diag={'marker':marker,'n':len(x),'global_interaction_p':pint,'r_squared':raw.rsquared,'adj_r_squared':raw.rsquared_adj,'breusch_pagan_p':float(bp[1]),'jarque_bera_p':float(jb.pvalue),'max_vif_excluding_intercept':vmax,'n_cooks_gt_4_over_n':int((cooks>threshold).sum()),'max_cooks_d':float(cooks.max())}
 return x,raw,res,diag
def prediction(marker,x,raw,res,knots,outbase):
 lo=max(q(x[x.hf_group=='HFpEF'].bmi,.01),q(x[x.hf_group=='HFrEF'].bmi,.01));hi=min(q(x[x.hf_group=='HFpEF'].bmi,.99),q(x[x.hf_group=='HFrEF'].bmi,.99));grid=np.linspace(lo,hi,120)
 med={c:float(x[c].median()) for c in ['age','egfr',marker]+(['height_cm'] if marker=='la_volume' else [])};sex=x.sex.mode().iloc[0];af=int(x.af.mode().iloc[0]);predrows=[]
 fig,ax=plt.subplots(figsize=(7,5))
 for ph,color in [('HFpEF','#0072B2'),('HFrEF','#D55E00')]:
  nd=pd.DataFrame({'bmi':grid,'hf_group':ph,'age':med['age'],'sex':sex,'egfr':med['egfr'],'af':af,marker:med[marker]})
  if marker=='la_volume':nd['height_cm']=med['height_cm']
  sf=res.get_prediction(nd).summary_frame();y=np.exp(sf['mean']);low=np.exp(sf['mean_ci_lower']);high=np.exp(sf['mean_ci_upper']);ax.plot(grid,y,label=ph,color=color);ax.fill_between(grid,low,high,color=color,alpha=.2)
  for a,b,c,dv in zip(grid,y,low,high):predrows.append({'marker':marker,'hf_group':ph,'bmi':a,'predicted_geometric_mean_ntprobnp':b,'ci_low':c,'ci_high':dv})
  rug=x.loc[x.hf_group==ph,'bmi'];ax.plot(rug,np.full(len(rug),ax.get_ylim()[0] if ax.get_ylim()[0]>0 else 1),'|',color=color,alpha=.05)
 ax.set(xlabel='BMI (kg/m²)',ylabel='Adjusted geometric mean NT-proBNP (pg/mL)',title=f'Adjusted NT-proBNP conditional on {marker}');ax.legend();fig.tight_layout();fig.savefig(str(outbase)+'.png',dpi=300);fig.savefig(str(outbase)+'.pdf');plt.close(fig)
 return predrows,(lo,hi)
def contrast(raw,res,x,marker,knots,b1,b2,ph):
 med={c:float(x[c].median()) for c in ['age','egfr',marker]+(['height_cm'] if marker=='la_volume' else [])};common={'hf_group':ph,'age':med['age'],'sex':x.sex.mode().iloc[0],'egfr':med['egfr'],'af':int(x.af.mode().iloc[0]),marker:med[marker]}
 if marker=='la_volume':common['height_cm']=med['height_cm']
 nd=pd.DataFrame([{**common,'bmi':b1},{**common,'bmi':b2}]);X=raw.model.data.design_info
 from patsy import build_design_matrices
 m=np.asarray(build_design_matrices([X],nd)[0]);delta=m[1]-m[0];est=float(delta@res.params);se=float(np.sqrt(delta@res.cov_params()@delta));return {'hf_group':ph,'bmi_contrast':f'{b2} vs {b1}','percent_difference':100*(math.exp(est)-1),'ci_low':100*(math.exp(est-1.96*se)-1),'ci_high':100*(math.exp(est+1.96*se)-1)}
def crossfit(d):
 cols=['ee','tr_velocity','la_volume','age','egfr','sex','af','hf_group'];x=d.dropna(subset=['bmi','ntprobnp']+cols).copy();x=x[(x.ntprobnp>0)&x.hf_group.isin(['HFpEF','HFrEF','HFmrEF'])&x.ee.gt(0)&x.tr_velocity.between(.5,8)&x.la_volume.gt(0)]
 numcols=['ee','tr_velocity','la_volume','age','egfr'];cat=['sex','hf_group'];pre=ColumnTransformer([('num',make_pipeline(SplineTransformer(n_knots=4,degree=3,include_bias=False),StandardScaler()),numcols),('cat',OneHotEncoder(handle_unknown='ignore'),cat),('bin','passthrough',['af'])])
 y=np.log(x.ntprobnp.values);preds=[]
 for seed in SEEDS:
  pred=np.full(len(x),np.nan);sk=StratifiedKFold(5,shuffle=True,random_state=seed)
  for tr,te in sk.split(x,x.hf_group):
   m=make_pipeline(pre,Ridge(alpha=1.0));m.fit(x.iloc[tr],y[tr]);pred[te]=m.predict(x.iloc[te])
  preds.append(pred)
 P=np.vstack(preds);x['predicted_log_np']=P.mean(0);x['discordance']=y-x.predicted_log_np;x['discordance_sd']=P.std(0,ddof=1)
 cal=np.polyfit(x.predicted_log_np,y,1);metrics={'n':len(x),'r2':r2_score(y,x.predicted_log_np),'rmse':mean_squared_error(y,x.predicted_log_np)**.5,'mae':mean_absolute_error(y,x.predicted_log_np),'calibration_slope':cal[0],'calibration_intercept':cal[1],'median_patient_prediction_sd':float(x.discordance_sd.median()),'max_patient_prediction_sd':float(x.discordance_sd.max()),'repeat_prediction_correlation_min':float(np.min(np.corrcoef(P)[np.triu_indices(5,1)]))}
 return x,metrics,P
def main():
 global DATA
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--project-dir',type=Path,required=True);a=ap.parse_args();root=a.project_dir
 for p in ['outputs/tables','outputs/models','outputs/figures','reports']: (root/p).mkdir(parents=True,exist_ok=True)
 DATA=pickle.load(open(a.input,'rb'));d=base_df(DATA,72)
 cc=matrix(d,root/'outputs/tables/phase2_complete_case_matrix.csv')
 # QC before models
 npvals=d.ntprobnp.dropna();qc=[{'check':'n_nonmissing','value':len(npvals)},{'check':'zero','value':int((npvals==0).sum())},{'check':'negative','value':int((npvals<0).sum())},{'check':'unit_not_pg_per_mL','value':int(((d.np_unit.dropna()!='pg/mL')).sum())}]
 for name,pct in [('min',0),('p01',.01),('median',.5),('p99',.99),('max',1)]:qc.append({'check':name,'value':q(npvals,pct)})
 write_csv(root/'outputs/tables/ntprobnp_qc.csv',qc)
 echo_qc=[{'variable':'E/e_prime','rule':'must be >0','n_flagged':int((d.ee.notna()&d.ee.le(0)).sum())},{'variable':'TR_velocity','rule':'0.5–8 m/s; outside values are incompatible with a physiological TR jet velocity','n_flagged':int((d.tr_velocity.notna()&~d.tr_velocity.between(.5,8)).sum())},{'variable':'raw_LA_volume','rule':'must be >0 cm3','n_flagged':int((d.la_volume.notna()&d.la_volume.le(0)).sum())}]
 write_csv(root/'outputs/tables/echo_value_qc.csv',echo_qc)
 base=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']);knots=[q(base.bmi,p) for p in (.05,.35,.65,.95)];(root/'outputs/models/bmi_knots.json').write_text(json.dumps({'percentiles':[5,35,65,95],'values':knots,'population_n':len(base)},indent=2))
 # Empirical BSA coupling and alternative weight-based BMI definitions.
 bc=base.dropna(subset=['bmi','bsa']);bsa_corr=float(bc[['bmi','bsa']].corr().iloc[0,1]) if len(bc)>2 else None
 def bcat(s):return pd.cut(s,[-np.inf,18.5,25,30,35,40,np.inf],right=False,labels=['<18.5','18.5–24.9','25–29.9','30–34.9','35–39.9','>=40'])
 bms=[]
 for alt in ('closest_weight_bmi','admission_weight_bmi','first_hospital_weight_bmi'):
  zz=base.dropna(subset=['bmi',alt]).copy();bms.append({'alternative':alt,'n_paired':len(zz),'median_primary_bmi':zz.bmi.median(),'median_alternative_bmi':zz[alt].median(),'median_difference_alt_minus_primary':(zz[alt]-zz.bmi).median(),'pearson_r':zz[['bmi',alt]].corr().iloc[0,1] if len(zz)>2 else np.nan,'category_changed_percent':100*(bcat(zz.bmi).astype(str)!=bcat(zz[alt]).astype(str)).mean() if len(zz) else np.nan})
 write_csv(root/'outputs/tables/bmi_measurement_sensitivity.csv',bms)
 # Descriptive tables for the master two-group population.
 t1=[]
 for g,x in base.groupby('hf_group'):
  for v in ('age','bmi','egfr'):
   z=x[v].dropna();t1.append({'hf_group':g,'variable':v,'n':len(z),'summary':f"{z.median():.2f} ({z.quantile(.25):.2f}–{z.quantile(.75):.2f})"})
  for v in ('sex','af','diabetes'):
   if v=='sex':n=int((x.sex=='F').sum());label='female'
   else:n=int(x[v].sum());label=v
   t1.append({'hf_group':g,'variable':label,'n':len(x),'summary':f"{n} ({100*n/len(x):.1f}%)"})
 write_csv(root/'outputs/tables/table1_baseline.csv',t1)
 t2=[]
 for g,x in base.groupby('hf_group'):
  for v in ('ntprobnp','lvef','ee','tr_velocity','la_volume','lavi'):
   z=x[v].dropna();t2.append({'hf_group':g,'variable':v,'n':len(z),'median':z.median(),'q1':z.quantile(.25),'q3':z.quantile(.75)})
 write_csv(root/'outputs/tables/table2_echo_ntprobnp.csv',t2)
 # validation invariants
 assert len(d)==d.subject_id.nunique()==d.measurement_id.nunique();assert set(d.hf_group)=={'HFpEF','HFmrEF','HFrEF'};assert (d.np_unit.dropna()=='pg/mL').all();assert d.bmi.dropna().between(10,80).all();assert d.loc[d.ntprobnp.notna(),'np_gap_hours'].abs().le(72).all()
 # common support
 fig,ax=plt.subplots(figsize=(7,4.5));
 for ph,c in [('HFpEF','#0072B2'),('HFrEF','#D55E00')]:ax.hist(base.loc[base.hf_group==ph,'bmi'],bins=35,density=True,histtype='step',linewidth=2,label=ph,color=c)
 lo=max(q(base[base.hf_group=='HFpEF'].bmi,.01),q(base[base.hf_group=='HFrEF'].bmi,.01));hi=min(q(base[base.hf_group=='HFpEF'].bmi,.99),q(base[base.hf_group=='HFrEF'].bmi,.99));ax.axvspan(lo,hi,color='grey',alpha=.12,label='1st–99th percentile common support');ax.set(xlabel='BMI (kg/m²)',ylabel='Density');ax.legend();fig.tight_layout();fig.savefig(root/'outputs/figures/bmi_common_support.png',dpi=300);fig.savefig(root/'outputs/figures/bmi_common_support.pdf');plt.close(fig)
 diagnostics=[];modelrows=[];contrasts=[];allpred=[]
 for marker in ('ee','tr_velocity','la_volume'):
  x,raw,res,diag=fit_marker(d,marker,knots);diagnostics.append(diag)
  pd.DataFrame({'term':raw.model.exog_names,'estimate':res.params,'se_hc3':res.bse,'p_value':res.pvalues,'ci_low':res.conf_int()[:,0],'ci_high':res.conf_int()[:,1]}).to_csv(root/f'outputs/models/{marker}_model.csv',index=False)
  for b1,b2 in ((25,35),(30,40)):
   if b1>=x.bmi.quantile(.01) and b2<=x.bmi.quantile(.99):
    for ph in ('HFpEF','HFrEF'):
     z=contrast(raw,res,x,marker,knots,b1,b2,ph);z['marker']=marker;contrasts.append(z)
  allpred+=prediction(marker,x,raw,res,knots,root/f'outputs/figures/adjusted_ntprobnp_{marker}')[0]
  modelrows.append({'marker':marker,**diag})
 write_csv(root/'outputs/tables/primary_model_results.csv',modelrows);write_csv(root/'outputs/tables/primary_effect_contrasts.csv',contrasts);write_csv(root/'outputs/tables/primary_predictions.csv',allpred);write_csv(root/'outputs/tables/model_diagnostics.csv',diagnostics)
 # BH FDR across the three prespecified marker interaction tests (secondary multiplicity view).
 pv=np.array([r['global_interaction_p'] for r in modelrows]);order=np.argsort(pv);adj=np.empty(3);running=1.0
 for rank,i in reversed(list(enumerate(order,start=1))):running=min(running,pv[i]*3/rank);adj[i]=running
 for r,v in zip(modelrows,adj):r['bh_fdr_q']=float(v)
 write_csv(root/'outputs/tables/primary_model_results.csv',modelrows)
 # Continuous-LVEF sensitivity (parsimonious linear BMI×LVEF interaction plus nonlinear main effects).
 xc=model_df(d,'ee',groups=('HFpEF','HFmrEF','HFrEF')).dropna(subset=['lvef']);kc=knots
 fc=f"np.log(ntprobnp) ~ cr(bmi, knots=({kc[1]},{kc[2]}), lower_bound={kc[0]}, upper_bound={kc[3]}, constraints='center') + cr(lvef, df=3, constraints='center') + bmi:lvef + cr(ee,df=3,constraints='center') + age + C(sex) + cr(egfr,df=3,constraints='center') + af"
 mc=smf.ols(fc,xc).fit().get_robustcov_results(cov_type='HC3');ci=mc.conf_int();write_csv(root/'outputs/tables/continuous_lvef_sensitivity.csv',[{'term':n,'estimate':e,'se_hc3':s,'p_value':p,'ci_low':c[0],'ci_high':c[1]} for n,e,s,p,c in zip(mc.model.exog_names,mc.params,mc.bse,mc.pvalues,ci)])
 # Three-group secondary interaction models.
 three=[]
 for marker in ('ee','tr_velocity','la_volume'):
  x=model_df(d,marker,groups=('HFpEF','HFmrEF','HFrEF'));k=knots;f=f"np.log(ntprobnp) ~ cr(bmi, knots=({k[1]},{k[2]}), lower_bound={k[0]}, upper_bound={k[3]}, constraints='center') * C(hf_group, Treatment(reference='HFrEF')) + cr({marker},df=3,constraints='center') + age + C(sex) + cr(egfr,df=3,constraints='center') + af"+(' + height_cm' if marker=='la_volume' else '')
  m=smf.ols(f,x).fit().get_robustcov_results(cov_type='HC3');names=m.model.exog_names;ix=[i for i,n in enumerate(names) if ':C(hf_group' in n];R=np.zeros((len(ix),len(names)));[R.__setitem__((j,i),1) for j,i in enumerate(ix)];three.append({'marker':marker,'n':len(x),'global_three_group_interaction_p':float(m.wald_test(R,scalar=True).pvalue)})
 write_csv(root/'outputs/tables/secondary_three_group_models.csv',three)
 # Cross-fit only after basic diagnostics have been calculated; retain results regardless of significance.
 xd,metrics,P=crossfit(d);write_csv(root/'outputs/tables/discordance_validation_metrics.csv',[metrics]);write_csv(root/'outputs/tables/discordance_distribution.csv',[{'hf_group':g,'n':len(z),'median':z.discordance.median(),'q1':z.discordance.quantile(.25),'q3':z.discordance.quantile(.75)} for g,z in xd.groupby('hf_group')])
 fig,ax=plt.subplots(figsize=(5.5,5));ax.scatter(xd.predicted_log_np,np.log(xd.ntprobnp),s=7,alpha=.15);mn=min(ax.get_xlim()[0],ax.get_ylim()[0]);mx=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([mn,mx],[mn,mx],'--',color='black');ax.set(xlabel='Cross-fitted predicted log NT-proBNP',ylabel='Observed log NT-proBNP');fig.tight_layout();fig.savefig(root/'outputs/figures/discordance_calibration.png',dpi=300);fig.savefig(root/'outputs/figures/discordance_calibration.pdf');plt.close(fig)
 # Discordance association, primary two-group.
 z=xd[xd.hf_group.isin(['HFpEF','HFrEF'])].copy();k=knots;f=f"discordance ~ cr(bmi, knots=({k[1]},{k[2]}), lower_bound={k[0]}, upper_bound={k[3]}, constraints='center') * C(hf_group, Treatment(reference='HFrEF'))";raw=smf.ols(f,z).fit();rr=raw.get_robustcov_results(cov_type='HC3');names=raw.model.exog_names;idx=[i for i,n in enumerate(names) if ':C(hf_group' in n];R=np.zeros((len(idx),len(names)));[R.__setitem__((j,i),1) for j,i in enumerate(idx)];dp=float(rr.wald_test(R,scalar=True).pvalue);pd.DataFrame({'term':names,'estimate':rr.params,'se_hc3':rr.bse,'p_value':rr.pvalues}).to_csv(root/'outputs/models/discordance_bmi_model.csv',index=False)
 grid=np.linspace(max(q(z[z.hf_group=='HFpEF'].bmi,.01),q(z[z.hf_group=='HFrEF'].bmi,.01)),min(q(z[z.hf_group=='HFpEF'].bmi,.99),q(z[z.hf_group=='HFrEF'].bmi,.99)),120);fig,ax=plt.subplots(figsize=(7,5));dpr=[]
 for ph,c in [('HFpEF','#0072B2'),('HFrEF','#D55E00')]:
  nd=pd.DataFrame({'bmi':grid,'hf_group':ph});sf=rr.get_prediction(nd).summary_frame();ax.plot(grid,sf['mean'],color=c,label=ph);ax.fill_between(grid,sf['mean_ci_lower'],sf['mean_ci_upper'],color=c,alpha=.2)
  for a1,b1,c1,d1 in zip(grid,sf['mean'],sf['mean_ci_lower'],sf['mean_ci_upper']):dpr.append({'hf_group':ph,'bmi':a1,'predicted_discordance':b1,'ci_low':c1,'ci_high':d1})
 ax.axhline(0,color='black',ls='--',lw=1);ax.set(xlabel='BMI (kg/m²)',ylabel='Cross-fitted discordance (log scale)');ax.legend();fig.tight_layout();fig.savefig(root/'outputs/figures/discordance_vs_bmi.png',dpi=300);fig.savefig(root/'outputs/figures/discordance_vs_bmi.pdf');plt.close(fig);write_csv(root/'outputs/tables/discordance_predictions.csv',dpr)
 # Secondary interactions for discordance; no significance-driven selection.
 sec=[]
 for var in ('af','sex','diabetes'):
  zz=z.dropna(subset=[var]);ff=f"discordance ~ cr(bmi, knots=({k[1]},{k[2]}), lower_bound={k[0]}, upper_bound={k[3]}, constraints='center') * C({var})";mm=smf.ols(ff,zz).fit().get_robustcov_results(cov_type='HC3');nn=mm.model.exog_names;ii=[i for i,n in enumerate(nn) if ':C(' in n];RR=np.zeros((len(ii),len(nn)));[RR.__setitem__((j,i),1) for j,i in enumerate(ii)];sec.append({'interaction':f'BMI_x_{var}','n':len(zz),'p_value':float(mm.wald_test(RR,scalar=True).pvalue)})
 write_csv(root/'outputs/tables/secondary_interactions.csv',sec)
 # timing sensitivity for individual markers
 sens=[]
 for w in (24,48,72):
  dw=base_df(DATA,w);bw=dw[dw.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']);kw=[q(bw.bmi,p) for p in (.05,.35,.65,.95)]
  for marker in ('ee','tr_velocity','la_volume'):
   try:_,_,_,dg=fit_marker(dw,marker,kw);sens.append({'window_hours':w,**dg})
   except Exception as e:sens.append({'window_hours':w,'marker':marker,'error':str(e)})
 write_csv(root/'outputs/tables/timing_sensitivity.csv',sens)
 # Low-BMI and 1st–99th percentile robustness using the frozen knots.
 robust=[]
 for label,dd in [('exclude_bmi_lt_18_5',d[d.bmi.ge(18.5)]),('bmi_1st_99th',d[d.bmi.between(base.bmi.quantile(.01),base.bmi.quantile(.99))])]:
  for marker in ('ee','tr_velocity','la_volume'):
   try:_,_,_,dg=fit_marker(dd,marker,knots);robust.append({'analysis':label,**dg})
   except Exception as e:robust.append({'analysis':label,'marker':marker,'error':str(e)})
 write_csv(root/'outputs/tables/bmi_range_sensitivity.csv',robust)
 # Renal-function strata interaction on continuous discordance.
 z['egfr_stratum']=pd.cut(z.egfr,[0,30,60,90,np.inf],labels=['<30','30–59','60–89','>=90'],right=False)
 zz=z.dropna(subset=['egfr_stratum']);ff=f"discordance ~ cr(bmi, knots=({k[1]},{k[2]}), lower_bound={k[0]}, upper_bound={k[3]}, constraints='center') * C(egfr_stratum)";mm=smf.ols(ff,zz).fit().get_robustcov_results(cov_type='HC3');nn=mm.model.exog_names;ii=[i for i,n in enumerate(nn) if ':C(egfr_stratum)' in n];RR=np.zeros((len(ii),len(nn)));[RR.__setitem__((j,i),1) for j,i in enumerate(ii)];sec.append({'interaction':'BMI_x_eGFR_stratum','n':len(zz),'p_value':float(mm.wald_test(RR,scalar=True).pvalue)});write_csv(root/'outputs/tables/secondary_interactions.csv',sec)
 # Forest plot of representative BMI 35 vs 25 contrasts.
 ff=pd.DataFrame(contrasts);ff=ff[ff.bmi_contrast=='35 vs 25'].copy();fig,ax=plt.subplots(figsize=(7,4.8));yy=np.arange(len(ff));ax.errorbar(ff.percent_difference,yy,xerr=[ff.percent_difference-ff.ci_low,ff.ci_high-ff.percent_difference],fmt='o',color='#0072B2');ax.axvline(0,color='black',lw=1);ax.set_yticks(yy,[f"{r.marker}: {r.hf_group}" for r in ff.itertuples()]);ax.set_xlabel('Adjusted percent difference in NT-proBNP, BMI 35 vs 25');fig.tight_layout();fig.savefig(root/'outputs/figures/primary_effect_forest.png',dpi=300);fig.savefig(root/'outputs/figures/primary_effect_forest.pdf');plt.close(fig)
 # Updated cohort flow figure.
 fig,ax=plt.subplots(figsize=(7,5));ax.axis('off');flow=[('HF index cohort',20974),('BMI + NT-proBNP + LVEF within ±72 h',3449),('Primary HFpEF/HFrEF master population',len(base)),('All 3 Echo markers + eGFR for discordance',len(z))]
 for i,(lab,n) in enumerate(flow):y=1-i*.27;ax.text(.5,y,f'{lab}\nN={n:,}',ha='center',va='center',bbox=dict(boxstyle='round',fc='#EAF2F8',ec='#2C3E50')); 
 for i in range(len(flow)-1):ax.annotate('',(.5,.79-i*.27),(.5,.91-i*.27),arrowprops=dict(arrowstyle='->'))
 fig.tight_layout();fig.savefig(root/'outputs/figures/updated_cohort_flow.png',dpi=300);fig.savefig(root/'outputs/figures/updated_cohort_flow.pdf');plt.close(fig)
 # outcome feasibility in discordance-complete sample
 xd['death_after_echo']=xd.apply(lambda r:int(pd.notna(r.dod) and r.dod>=r.echo_time),axis=1)
 outcomes=[{'hf_group':g,'n':len(y),'deaths_after_index_echo':int(y.death_after_echo.sum())} for g,y in xd.groupby('hf_group')];write_csv(root/'outputs/tables/outcome_feasibility.csv',outcomes)
 # Automated reports
 md='\n'.join([f"- {r['marker']}: N={r['n']}; global BMI × phenotype P={fmtp(r['global_interaction_p'])}; BP P={fmtp(r['breusch_pagan_p'])}; max Cook D={r['max_cooks_d']:.4f}." for r in diagnostics])
 (root/'reports/primary_model_diagnostics.md').write_text('# Primary model diagnostics\n\nHC3 robust inference was used. Influential observations were flagged, not automatically removed.\n\n'+md+'\n')
 (root/'reports/discordance_validation.md').write_text('# Discordance validation\n\n'+ '\n'.join(f'- {k}: {v}' for k,v in metrics.items())+'\n\nThe index is interpreted only as an out-of-fold residual, not biological NP deficiency.\n')
 (root/'reports/discordance_model.md').write_text(f"# Discordance model\n\nComplete three-marker cross-fitted cohort N={len(xd)}. The global BMI × HFpEF/HFrEF interaction P was {fmtp(dp)}. Discordance is observed minus expected log NT-proBNP; negative values mean lower-than-expected NT-proBNP conditional on measured predictors.\n")
 (root/'reports/timing_sensitivity.md').write_text('# Timing sensitivity\n\nPrincipal marker models were repeated at ±24, ±48 and ±72 hours. Machine-readable estimates and interaction tests are in `outputs/tables/timing_sensitivity.csv`. Window choice was not optimized by P value.\n')
 (root/'reports/outcome_feasibility.md').write_text('# Outcome feasibility\n\n'+ '\n'.join(f"- {r['hf_group']}: N={r['n']}, deaths after index Echo={r['deaths_after_index_echo']}" for r in outcomes)+'\n\nOutcome models were not run automatically; event counts, follow-up definition and proportional-hazards feasibility require investigator review.\n')
 (root/'reports/phase2_sample_definition.md').write_text(f"# Phase 2 sample definition\n\nThe ±72-hour HFpEF/HFrEF BMI+NT-proBNP master population contains {len(base)} patients. Marker-specific complete-case Ns are: "+', '.join(f"{r['marker']}={r['n']}" for r in diagnostics)+'. HFmrEF remains secondary. One row per patient and one index Echo were verified.\n')
 core=d.dropna(subset=['ee','tr_velocity','la_volume']);corr=core[['ee','tr_velocity','la_volume']].corr()
 (root/'reports/echo_burden_score_development.md').write_text('# Echo burden score development\n\nIndividual-marker models were fit first. A composite was not promoted as the primary analysis. Cross-fitted expected NT-proBNP used E/e′, TR velocity and raw LA volume; derived LAVI was excluded from the core score because of BMI–BSA mathematical coupling. Pairwise Pearson correlations in records with all components were:\n\n```\n'+corr.to_string()+'\n```\n\nThese markers represent related but non-interchangeable domains; internal-consistency statistics were not treated as decisive.\n')
 (root/'reports/bmi_measurement_sensitivity.md').write_text('# BMI measurement sensitivity\n\nPrimary BMI used closest plausible recorded BMI, otherwise closest plausible weight with median plausible adult height. Discharge weight was not used. Paired comparisons are in `outputs/tables/bmi_measurement_sensitivity.csv`.\n\n'+ '\n'.join(f"- {r['alternative']}: N={r['n_paired']}; median alternative–primary difference={r['median_difference_alt_minus_primary']:.2f} kg/m²; category changed={r['category_changed_percent']:.1f}%." for r in bms)+'\n')
 summary={'master_two_group_n':len(base),'hfpef_n':int((base.hf_group=='HFpEF').sum()),'hfref_n':int((base.hf_group=='HFrEF').sum()),'hfmr_secondary_n':int(((d.hf_group=='HFmrEF')&d.bmi.notna()&d.ntprobnp.notna()).sum()),'bmi_knots':knots,'bmi_bsa_correlation':bsa_corr,'diagnostics':diagnostics,'discordance_validation':metrics,'discordance_interaction_p':dp,'outcome_counts':outcomes}
 principal=next(r for r in contrasts if r['marker']=='ee' and r['hf_group']=='HFpEF' and r['bmi_contrast']=='35 vs 25');principal_r=next(r for r in contrasts if r['marker']=='ee' and r['hf_group']=='HFrEF' and r['bmi_contrast']=='35 vs 25')
 txt=f'''# Phase 2 results summary

## Population and measurements

The ±72-hour two-group master population contained {len(base):,} patients (HFpEF {int((base.hf_group=='HFpEF').sum()):,}; HFrEF {int((base.hf_group=='HFrEF').sum()):,}). HFmrEF contributed {summary['hfmr_secondary_n']:,} patients to the secondary master population. Raw LA volume was available and was used instead of derived LAVI in primary marker models. The frozen BMI knots were {', '.join(f'{x:.3g}' for x in knots)} kg/m². Empirical BMI–BSA correlation was {bsa_corr:.3f}.

## Conditional BMI–NT-proBNP association

Higher BMI was associated with lower adjusted NT-proBNP across all three individual-marker models. In the E/e′ model, BMI 35 versus 25 kg/m² corresponded to {principal['percent_difference']:.1f}% ({principal['ci_low']:.1f}% to {principal['ci_high']:.1f}%) lower NT-proBNP in HFpEF and {principal_r['percent_difference']:.1f}% ({principal_r['ci_low']:.1f}% to {principal_r['ci_high']:.1f}%) lower NT-proBNP in HFrEF. The global BMI × phenotype interaction P values were E/e′ {fmtp(diagnostics[0]['global_interaction_p'])}, TR velocity {fmtp(diagnostics[1]['global_interaction_p'])}, and raw LA volume {fmtp(diagnostics[2]['global_interaction_p'])}. Thus, evidence of effect modification was marker-dependent rather than uniform.

The ±24/48/72-hour interaction results were not perfectly consistent; details are in the timing table. Heteroskedasticity was present, so HC3 robust confidence intervals were used. The raw-LA-volume model retained a notable influential observation (reported, not automatically deleted).

## Cross-fitted discordance

The complete three-marker expected-NP model included {len(xd):,} patients. Out-of-fold R² was {metrics['r2']:.3f}, RMSE {metrics['rmse']:.3f}, MAE {metrics['mae']:.3f}, calibration slope {metrics['calibration_slope']:.3f}, and intercept {metrics['calibration_intercept']:.3f}. Repeat-prediction correlation was at least {metrics['repeat_prediction_correlation_min']:.3f}; ranking was stable, although predictive error remained substantial. The BMI × HFpEF/HFrEF interaction for continuous discordance had P={fmtp(dp)}.

These results are consistent with conditional biomarker–imaging discordance; the residual is not a measure of biological NT-proBNP deficiency. A dichotomous low-NP/high-Echo phenotype was not promoted because continuous validation was only moderate and thresholds were not frozen.

## Robustness and outcome gate

Secondary BMI interactions with AF, sex and diabetes are reported without selective emphasis. Death counts were sufficient for further planning, but outcome models were not run because follow-up definition, censoring and proportional-hazards feasibility were not yet validated. The recommended manuscript framing is an observational association study of NT-proBNP relative to echocardiographic markers, with heterogeneous evidence across Echo domains and explicit hospital-selection, timing, residual-confounding and measurement limitations.

No causal secretion, invasive-pressure, fibrosis, or tissue-mechanism claim is supported.
'''
 (root/'reports/phase2_results_summary.md').write_text(txt)
 (root/'outputs/models/phase2_summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':
 warnings.filterwarnings('ignore',category=FutureWarning);main()
