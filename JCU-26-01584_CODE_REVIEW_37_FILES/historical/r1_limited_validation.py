#!/usr/bin/env python3
"""Authorized Phase R1 limited validation; exports aggregate/parameter-level outputs only."""
from __future__ import annotations

import csv, gzip, io, json, math, os, pickle, zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy import stats

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'BMI_NTproBNP_POST_REJECTION_R1'
PICKLE=ROOT/'work/phase2/analysis.pkl'
ECHO=Path(os.environ.get('JCU_ECHO_SOURCE', ''))
MIMIC=Path(os.environ.get('JCU_MIMIC_SOURCE', ''))
KNOTS=[20.135,26.7,32.2,47.1]
TOL={'coef':1e-10,'se':1e-10,'p':1e-10,'contrast_pp':1e-8}

def dt(x):
    try:return datetime.fromisoformat(x) if x else None
    except:return None
def num(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except:return None
def zreader(z,member):
    return csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=z.open(member)),encoding='utf-8-sig',newline=''))
def base_df(rows,w=72):
    return pd.DataFrame(rows).rename(columns={f'bmi_{w}':'bmi',f'ntprobnp_{w}':'ntprobnp',f'egfr_{w}':'egfr',f'np_gap_{w}':'np_gap_hours',f'bmi_gap_{w}':'bmi_gap_hours',f'np_unit_{w}':'np_unit'})
def model_df(d,marker):
    cols=['bmi','ntprobnp',marker,'age','sex','egfr','af','hf_group']+(['height_cm'] if marker=='la_volume' else [])
    x=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=cols).copy()
    x=x[(x.ntprobnp>0)&x.bmi.between(10,80)&x.egfr.gt(0)]
    if marker=='ee':x=x[x.ee.gt(0)]
    elif marker=='tr_velocity':x=x[x.tr_velocity.between(.5,8)]
    elif marker=='la_volume':x=x[x.la_volume.gt(0)]
    return x
def fit_ee(d):
    x=model_df(d,'ee');k=KNOTS
    f=f"np.log(ntprobnp) ~ cr(bmi, knots=({k[1]},{k[2]}), lower_bound={k[0]}, upper_bound={k[3]}, constraints='center') * C(hf_group, Treatment(reference='HFrEF')) + cr(ee, df=3, constraints='center') + age + C(sex) + cr(egfr, df=3, constraints='center') + af"
    raw=smf.ols(f,x).fit();res=raw.get_robustcov_results(cov_type='HC3')
    names=raw.model.exog_names;idx=[i for i,n in enumerate(names) if ':C(hf_group' in n]
    R=np.zeros((len(idx),len(names)))
    for j,i in enumerate(idx):R[j,i]=1
    p=float(res.wald_test(R,scalar=True).pvalue)
    return x,raw,res,p,f
def design_delta(raw,x,ph,b1=25,b2=35):
    common={'hf_group':ph,'age':float(x.age.median()),'sex':x.sex.mode().iloc[0],'egfr':float(x.egfr.median()),'af':int(x.af.mode().iloc[0]),'ee':float(x.ee.median())}
    nd=pd.DataFrame([{**common,'bmi':b1},{**common,'bmi':b2}])
    m=np.asarray(build_design_matrices([raw.model.data.design_info],nd)[0])
    return m[1]-m[0]
def contrast(res,delta):
    est=float(delta@res.params);se=float(np.sqrt(delta@res.cov_params()@delta));lo=est-1.96*se;hi=est+1.96*se
    return {'log_contrast':est,'se':se,'ci_log_low':lo,'ci_log_high':hi,'multiplicative_contrast':math.exp(est),'percent_difference':100*(math.exp(est)-1),'percent_ci_low':100*(math.exp(lo)-1),'percent_ci_high':100*(math.exp(hi)-1)}
def lineage(d,marker):
    cur=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']).copy()
    cur=cur[(cur.ntprobnp>0)&cur.bmi.between(10,80)]
    steps=[]
    def take(label,mask,source):
        nonlocal cur
        inp=len(cur);cur=cur[mask(cur)].copy();steps.append((marker,label,inp,inp-len(cur),len(cur),'unique patient/index admission/index TTE',source,'PASS'))
    if marker=='ee':take('valid E/e′ >0',lambda x:x.ee.notna()&x.ee.gt(0),'make_phase2.py:model_df')
    elif marker=='tr_velocity':take('TR velocity 0.5–8 m/s',lambda x:x.tr_velocity.notna()&x.tr_velocity.between(.5,8),'make_phase2.py:model_df')
    else:take('raw LA volume >0',lambda x:x.la_volume.notna()&x.la_volume.gt(0),'make_phase2.py:model_df')
    for col,label in [('age','age available'),('sex','sex available'),('egfr','eGFR available and >0'),('af','AF indicator available')]:
        if col=='egfr':take(label,lambda x:x.egfr.notna()&x.egfr.gt(0),'make_phase2.py:model_df')
        else:take(label,lambda x,c=col:x[c].notna(),'make_phase2.py:model_df')
    if marker=='la_volume':take('height available',lambda x:x.height_cm.notna(),'make_phase2.py:model_df')
    return steps,cur

def main():
    rows=pickle.load(open(PICKLE,'rb'));d=base_df(rows,72)
    # R1A lineage
    line=[];samples={}
    for marker in ('ee','tr_velocity','la_volume'):
        z,x=lineage(d,marker);line+=z;samples[marker]=x
    common_base=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']).copy();common_base=common_base[(common_base.ntprobnp>0)&common_base.bmi.between(10,80)]
    cur=common_base
    common_steps=[]
    specs=[('all three valid Echo markers',lambda x:x.ee.notna()&x.ee.gt(0)&x.tr_velocity.notna()&x.tr_velocity.between(.5,8)&x.la_volume.notna()&x.la_volume.gt(0)),('age available',lambda x:x.age.notna()),('sex available',lambda x:x.sex.notna()),('eGFR available and >0',lambda x:x.egfr.notna()&x.egfr.gt(0)),('AF indicator available',lambda x:x.af.notna()),('height available',lambda x:x.height_cm.notna())]
    for label,mask in specs:
        inp=len(cur);cur=cur[mask(cur)].copy();common_steps.append(('common',label,inp,inp-len(cur),len(cur),'unique patient/index admission/index TTE','build_phase15.py:common_cols','PASS'))
    line+=common_steps
    cols=['model','filter','input_n','excluded_n','remaining_n','unit','source_code','status']
    pd.DataFrame(line,columns=cols).to_csv(OUT/'01_denominator_reconciliation/FINAL_MODEL_SAMPLE_LINEAGE.csv',index=False)
    unit={'observations':len(d),'unique_patients':int(d.subject_id.nunique()),'unique_admissions':int(d.hadm_id.nunique()),'unique_echo_studies':int(d.measurement_id.nunique()),'repeated_patients':int((d.subject_id.value_counts()>1).sum()),'max_observations_per_patient':int(d.subject_id.value_counts().max())}
    # R1B exact model reproduction
    x,raw,res,gp,formula=fit_ee(d);frozen=pd.read_csv(ROOT/'outputs/project/outputs/models/ee_model.csv')
    current=pd.DataFrame({'term':raw.model.exog_names,'estimate':res.params,'se_hc3':res.bse,'p_value':res.pvalues,'ci_low':res.conf_int()[:,0],'ci_high':res.conf_int()[:,1]})
    merged=frozen.merge(current,on='term',suffixes=('_frozen','_r1'),validate='one_to_one')
    maxcoef=float((merged.estimate_frozen-merged.estimate_r1).abs().max());maxse=float((merged.se_hc3_frozen-merged.se_hc3_r1).abs().max())
    deltas={ph:design_delta(raw,x,ph) for ph in ('HFpEF','HFrEF')};cons={ph:contrast(res,de) for ph,de in deltas.items()}
    frozen_cons=pd.read_csv(ROOT/'outputs/project/outputs/tables/primary_effect_contrasts.csv');frozen_cons=frozen_cons[(frozen_cons.marker=='ee')&(frozen_cons.bmi_contrast=='35 vs 25')]
    cmax=0.0
    for ph in ('HFpEF','HFrEF'):
        q=frozen_cons[frozen_cons.hf_group==ph].iloc[0];cmax=max(cmax,abs(q.percent_difference-cons[ph]['percent_difference']),abs(q.ci_low-cons[ph]['percent_ci_low']),abs(q.ci_high-cons[ph]['percent_ci_high']))
    gp0=float(pd.read_csv(ROOT/'outputs/project/outputs/tables/primary_model_results.csv').query("marker=='ee'").iloc[0].global_interaction_p)
    passed=(len(x)==1808 and list(frozen.term)==list(current.term) and maxcoef<=TOL['coef'] and maxse<=TOL['se'] and abs(gp-gp0)<=TOL['p'] and cmax<=TOL['contrast_pp'])
    if not passed:
        raise RuntimeError(json.dumps({'reproduction_failed':True,'n':len(x),'maxcoef':maxcoef,'maxse':maxse,'p_diff':abs(gp-gp0),'contrast_diff':cmax}))
    current.to_csv(OUT/'02_original_model_recovery/REPRODUCED_EE_MODEL_PARAMETERS.csv',index=False)
    cov=pd.DataFrame(res.cov_params(),index=raw.model.exog_names,columns=raw.model.exog_names);cov.to_csv(OUT/'02_original_model_recovery/EE_MODEL_HC3_COVARIANCE.csv')
    # R1C one new contrast
    c=deltas['HFpEF']-deltas['HFrEF'];bc=contrast(res,c);z=bc['log_contrast']/bc['se'];bc['p_value_two_sided']=float(2*stats.norm.sf(abs(z)));bc['ratio_of_ratios']=bc.pop('multiplicative_contrast');bc['ratio_ci_low']=math.exp(bc['ci_log_low']);bc['ratio_ci_high']=math.exp(bc['ci_log_high'])
    pd.DataFrame([{'contrast':'[HFpEF log ratio BMI35/25] - [HFrEF log ratio BMI35/25]',**bc}]).to_csv(OUT/'03_specific_contrast/BMI35_VS25_BETWEEN_PHENOTYPE_CONTRAST.csv',index=False)
    # R1D historical LVEF audit and sensitivity.
    bysid={str(r['subject_id']):r for r in rows};primary_sids={str(r.subject_id) for _,r in d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=['bmi','ntprobnp']).iterrows()}
    admit={}
    with zipfile.ZipFile(MIMIC) as z:
        for r in zreader(z,'mimic-iv-3.1/hosp/admissions.csv.gz'):
            if r['subject_id'] in primary_sids:admit[r['hadm_id']]=dt(r['admittime'])
    studies=defaultdict(lambda:{'sid':None,'time':None,'v':{}});W={'lvef','lvef_upper','biplane_lvef','lvef_3d'}
    with gzip.open(ECHO,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['subject_id'] not in primary_sids or r['test_type']!='tte' or r['measurement'] not in W:continue
            s=studies[r['measurement_id']];s['sid']=r['subject_id'];s['time']=dt(r['measurement_datetime']);v=num(r['result'])
            if v is not None:s['v'][r['measurement']]=v
    prior_low=set();prior_any=set();prior_hosp=set();same_admission_earlier=set();prior_days=[]
    for s in studies.values():
        sid=s['sid'];idx=bysid[sid]
        if idx['hf_group']!='HFpEF' or idx['bmi_72'] is None or idx['ntprobnp_72'] is None or not s['time'] or s['time']>=idx['echo_time']:continue
        v=s['v'];ef=None
        for k in ('biplane_lvef','lvef_3d'):
            if k in v:ef=v[k];break
        if ef is None and 'lvef' in v:
            lo=v['lvef'];hi=v.get('lvef_upper');ef=(lo+hi)/2 if hi is not None and hi>=lo else lo
        if ef is None or not 5<=ef<=90:continue
        prior_any.add(sid)
        if ef<=40:
            prior_low.add(sid);prior_days.append((idx['echo_time']-s['time']).total_seconds()/86400)
            at=admit.get(str(idx['hadm_id']))
            if at and s['time']>=at:same_admission_earlier.add(sid)
            else:prior_hosp.add(sid)
    # aggregate overlaps before exclusion
    def overlap(sample):return int(sample.subject_id.astype(str).isin(prior_low).sum())
    common=cur
    overlaps={'original_possible_cases':len(prior_low),'with_usable_historical_lvef':len(prior_any),'earlier_in_same_index_admission':len(same_admission_earlier),'before_index_admission':len(prior_hosp),'primary_ee_model':overlap(samples['ee']),'primary_ee_hfpef':int(samples['ee'].query("hf_group=='HFpEF'").subject_id.astype(str).isin(prior_low).sum()),'tr_model':overlap(samples['tr_velocity']),'la_model':overlap(samples['la_volume']),'common_sample':overlap(common)}
    excluded_mask=d.subject_id.astype(str).isin(prior_low)&d.hf_group.eq('HFpEF');ds=d[~excluded_mask].copy();xs,raws,ress,gps,_=fit_ee(ds);sens_cons={ph:contrast(ress,design_delta(raws,xs,ph)) for ph in ('HFpEF','HFrEF')}
    flow=[{'step':'Original primary two-phenotype cohort','input_n':3088,'excluded_n':0,'remaining_n':3088},{'step':'Verified historical LVEF ≤40% among original HFpEF','input_n':3088,'excluded_n':len(prior_low),'remaining_n':3088-len(prior_low)},{'step':'Original E/e′ complete-case requirements after exclusion','input_n':3088-len(prior_low),'excluded_n':3088-len(prior_low)-len(xs),'remaining_n':len(xs)}]
    pd.DataFrame(flow).to_csv(OUT/'04_historical_EF_sensitivity/HISTORICAL_EF_EXCLUSION_FLOW.csv',index=False)
    sr=[]
    for label,N,hpn,hrn,p,cc in [('original',len(x),int((x.hf_group=='HFpEF').sum()),int((x.hf_group=='HFrEF').sum()),gp,cons),('historical_EF_exclusion',len(xs),int((xs.hf_group=='HFpEF').sum()),int((xs.hf_group=='HFrEF').sum()),gps,sens_cons)]:
        sr.append({'analysis':label,'n':N,'HFpEF_n':hpn,'HFrEF_n':hrn,'global_interaction_p':p,'HFpEF_percent_difference':cc['HFpEF']['percent_difference'],'HFpEF_ci_low':cc['HFpEF']['percent_ci_low'],'HFpEF_ci_high':cc['HFpEF']['percent_ci_high'],'HFrEF_percent_difference':cc['HFrEF']['percent_difference'],'HFrEF_ci_low':cc['HFrEF']['percent_ci_low'],'HFrEF_ci_high':cc['HFrEF']['percent_ci_high']})
    pd.DataFrame(sr).to_csv(OUT/'04_historical_EF_sensitivity/HISTORICAL_EF_SENSITIVITY_RESULTS.csv',index=False)
    # R1E recover existing results only
    tw=pd.read_csv(ROOT/'outputs/project/outputs/tables/timing_window_robustness.csv');tw.to_csv(OUT/'05_temporal_reconciliation/EXISTING_TIME_WINDOW_COMPARISON.csv',index=False)
    summary={'unit':unit,'lineage_final':{k:len(v) for k,v in samples.items()}|{'common':len(common)},'reproduction':{'pass':passed,'n':len(x),'max_abs_coefficient_difference':maxcoef,'max_abs_hc3_se_difference':maxse,'global_p_difference':abs(gp-gp0),'max_contrast_difference_percentage_points':cmax,'global_p':gp,'formula':formula},'original_contrasts':cons,'specific_contrast':bc,'historical':{'overlaps':overlaps,'prior_low_days_median':float(np.median(prior_days)) if prior_days else None,'sensitivity_n':len(xs),'sensitivity_HFpEF_n':int((xs.hf_group=='HFpEF').sum()),'sensitivity_HFrEF_n':int((xs.hf_group=='HFrEF').sum()),'sensitivity_global_p':gps,'sensitivity_contrasts':sens_cons},'temporal_rows':tw.to_dict('records')}
    conv=lambda o:o.item() if isinstance(o,np.generic) else str(o)
    (OUT/'R1_AGGREGATE_RESULTS.json').write_text(json.dumps(summary,indent=2,default=conv),encoding='utf-8')
    print(json.dumps(summary,indent=2,default=conv))

if __name__=='__main__':main()
