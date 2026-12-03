#!/usr/bin/env python3
"""Phase-1 feasibility audit for local MIMIC-IV 3.1 + MIMIC-IV-Echo.

Patient-level intermediates stay under --work-dir. Reports contain aggregates only.
No final regression or outcome model is run by this program.
"""
from __future__ import annotations

import argparse, csv, gzip, io, json, math, pickle, re, statistics, zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SEED = 20260930
WINDOWS = (24, 48, 72, 168)
NP_ITEMS = {"50963": "NT-proBNP"}
LAB_ITEMS = {"50912": "creatinine", "50983": "sodium", "51222": "hemoglobin", "50862": "albumin", "50931": "glucose", "50852": "hba1c"}
ECHO_NAMES = {
    "lvef", "lvef_upper", "biplane_lvef", "lvef_3d", "mean_E_to_eprime", "e_e_prime",
    "lateral_E_to_eprime", "septal_E_to_eprime", "lat_e_prime", "sept_e_prime", "la_vol",
    "body_surface_area", "tr_velocity", "tr_mmhg", "tapse", "rv_function", "ivc_diam", "ivc",
    "lvedd", "lvesd", "biplane_lvedv", "biplane_lvesv", "septal_thickness", "inf_lat_thickness",
    "resting_sbp", "resting_dbp", "resting_hr",
}

def dt(x):
    if not x: return None
    try: return datetime.fromisoformat(x)
    except ValueError: return None

def num(x):
    try: return float(x)
    except (ValueError, TypeError): return None

def quant(x, p):
    x=sorted(v for v in x if v is not None and math.isfinite(v))
    if not x: return None
    z=(len(x)-1)*p; a=int(z); b=min(a+1,len(x)-1); return x[a]+(x[b]-x[a])*(z-a)

def summary(x):
    x=[v for v in x if v is not None and math.isfinite(v)]
    return {"n":len(x),"median":quant(x,.5),"q1":quant(x,.25),"q3":quant(x,.75),"p01":quant(x,.01),"p99":quant(x,.99)}

def zreader(zf, short):
    member=f"mimic-iv-3.1/{short}"
    return csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=zf.open(member)),encoding="utf-8-sig",newline=""))

def closest(records, when, hours, prefer_before=True):
    choices=[]
    for t,v,u in records:
        d=(t-when).total_seconds()/3600
        if abs(d)<=hours:
            choices.append((abs(d), 0 if (prefer_before and d<=0) else 1, t, v, u, d))
    return min(choices, default=None)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mimic-zip',type=Path,required=True); ap.add_argument('--echo-dir',type=Path,required=True)
    ap.add_argument('--project-dir',type=Path,default=Path('.')); ap.add_argument('--work-dir',type=Path,required=True)
    a=ap.parse_args(); a.work_dir.mkdir(parents=True,exist_ok=True)
    for d in ('data','reports','outputs/tables','outputs/figures','outputs/logs'): (a.project_dir/d).mkdir(parents=True,exist_ok=True)

    # Echo: aggregate selected variables to one record per structured TTE measurement_id.
    echo={}; variants=defaultdict(lambda:{"rows":0,"nonmissing":0,"subjects":set(),"studies":set(),"values":[]})
    with gzip.open(a.echo_dir/'structured-measurement.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['test_type'],r['measurement'],r['measurement_description'],r['unit'])
            q=variants[key]; q['rows']+=1; q['studies'].add(r['measurement_id']); q['subjects'].add(r['subject_id'])
            v=num(r['result'])
            if r['result'].strip():
                q['nonmissing']+=1
                if v is not None: q['values'].append(v)
            if r['test_type']=='tte' and r['measurement'] in ECHO_NAMES:
                e=echo.setdefault(r['measurement_id'],{'subject_id':r['subject_id'],'time':dt(r['measurement_datetime']),'values':{}})
                if r['result'].strip(): e['values'][r['measurement']]=(v if v is not None else r['result'],r['unit'])
    echo_subjects={e['subject_id'] for e in echo.values()}

    # MIMIC clinical tables.
    with zipfile.ZipFile(a.mimic_zip) as z:
        patients={}; admissions={}; adm_by_subject=defaultdict(list)
        for r in zreader(z,'hosp/patients.csv.gz'):
            if r['subject_id'] in echo_subjects: patients[r['subject_id']]=r
        for r in zreader(z,'hosp/admissions.csv.gz'):
            if r['subject_id'] in echo_subjects:
                admissions[r['hadm_id']]=r; adm_by_subject[r['subject_id']].append(r)
        hf_hadm=set()
        for r in zreader(z,'hosp/diagnoses_icd.csv.gz'):
            c=r['icd_code'].upper().replace('.','')
            if (r['icd_version']=='9' and c.startswith('428')) or (r['icd_version']=='10' and c.startswith('I50')): hf_hadm.add(r['hadm_id'])
        # OMR anthropometrics (all echo subjects only).
        omr=defaultdict(lambda:defaultdict(list)); omr_counts=Counter()
        for r in zreader(z,'hosp/omr.csv.gz'):
            if r['subject_id'] not in echo_subjects: continue
            name=r['result_name']; t=dt(r['chartdate']); raw=r['result_value']; v=num(raw.split('/')[0].strip())
            if t is None or v is None: continue
            low=name.lower(); kind=None; unit=''
            if 'bmi' in low: kind='bmi'; unit='kg/m2'
            elif 'weight' in low:
                kind='weight'; unit='lb' if 'lbs' in low else 'unknown'
            elif 'height' in low:
                kind='height'; unit='in' if 'inches' in low else 'unknown'
            if kind: omr[r['subject_id']][kind].append((t,v,unit)); omr_counts[name]+=1
        # Relevant laboratory events, including NP and renal covariate.
        labs=defaultdict(lambda:defaultdict(list)); lab_units=defaultdict(Counter); lab_n=Counter(); lab_subjects=defaultdict(set); lab_dates=defaultdict(list)
        wanted=set(NP_ITEMS)|set(LAB_ITEMS)
        for r in zreader(z,'hosp/labevents.csv.gz'):
            if r['itemid'] not in wanted or r['subject_id'] not in echo_subjects: continue
            v=num(r['valuenum']); t=dt(r['charttime'])
            if v is None or t is None: continue
            assay=NP_ITEMS.get(r['itemid'],LAB_ITEMS.get(r['itemid']))
            labs[r['subject_id']][assay].append((t,v,r['valueuom']))
            lab_units[assay][r['valueuom']]+=1; lab_n[assay]+=1; lab_subjects[assay].add(r['subject_id']); lab_dates[assay].append(t)

    # Derive echo variables and choose index TTE occurring in a documented-HF admission.
    for e in echo.values():
        v=e['values']; ef=None; src=None
        for name in ('biplane_lvef','lvef_3d'):
            if name in v and isinstance(v[name][0],float): ef=v[name][0]; src=name; break
        if ef is None and 'lvef' in v:
            lo=v['lvef'][0]; hi=v.get('lvef_upper',(None,''))[0]
            if isinstance(lo,float): ef=(lo+hi)/2 if isinstance(hi,float) and hi>=lo else lo; src='lvef_midpoint' if isinstance(hi,float) and hi>=lo else 'lvef'
        e['ef']=ef; e['ef_source']=src
        e['ee']=next((v[n][0] for n in ('mean_E_to_eprime','e_e_prime') if n in v and isinstance(v[n][0],float)),None)
        lav=v.get('la_vol',(None,''))[0]; bsa=v.get('body_surface_area',(None,''))[0]
        e['lavi']=lav/bsa if isinstance(lav,float) and isinstance(bsa,float) and bsa>0 else None
        e['trv']=v.get('tr_velocity',(None,''))[0] if isinstance(v.get('tr_velocity',(None,''))[0],float) else None
        e['pasp']=None # no resting RVSP/PASP field found; TR gradient is not relabeled as PASP.
    candidates=[]
    for mid,e in echo.items():
        if e['time'] is None or e['ef'] is None: continue
        for ad in adm_by_subject.get(e['subject_id'],[]):
            if ad['hadm_id'] not in hf_hadm: continue
            at,dis=dt(ad['admittime']),dt(ad['dischtime'])
            if at and dis and at<=e['time']<=dis:
                candidates.append((abs((e['time']-at).total_seconds()),e['time'],e['subject_id'],mid,ad['hadm_id']))
    chosen={}
    for row in sorted(candidates): chosen.setdefault(row[2],row)

    analytic=[]; outliers=[]; np_gaps=[]; bmi_gaps=[]
    for sid,(_,_,_,mid,hadm) in chosen.items():
        e=echo[mid]; ef=e['ef']; phenotype='HFrEF' if ef<=40 else ('HFmrEF' if ef<50 else 'HFpEF')
        p=patients.get(sid,{}); age=None
        if p and e['time']:
            age=num(p.get('anchor_age')); ay=num(p.get('anchor_year'))
            if age is not None and ay is not None: age += e['time'].year-ay
        heights=[]
        for t,v,u in omr[sid].get('height',[]):
            cm=v*2.54 if u=='in' else v
            if 120<=cm<=220: heights.append(cm)
            else: outliers.append(['height',u,v,'outside_120_220'])
        height=statistics.median(heights) if heights else None
        rec={'subject_id':sid,'mid':mid,'time':e['time'],'phenotype':phenotype,'age':age,'ef':ef,'ee':e['ee'],'lavi':e['lavi'],'pasp':None,'trv':e['trv']}
        for w in WINDOWS:
            npick=closest(labs[sid].get('NT-proBNP',[]),e['time'],w)
            bpick=closest(omr[sid].get('bmi',[]),e['time'],w)
            wpick=closest(omr[sid].get('weight',[]),e['time'],w)
            bmi=None; bgap=None; bsrc=None
            if bpick and 10<=bpick[3]<=80: bmi=bpick[3]; bgap=bpick[5]; bsrc='recorded_OMR'
            elif wpick and height:
                kg=wpick[3]*0.45359237 if wpick[4]=='lb' else wpick[3]
                calc=kg/(height/100)**2
                if 10<=calc<=80: bmi=calc; bgap=wpick[5]; bsrc='derived_weight_height'
            rec[f'bmi_{w}']=bmi; rec[f'bmi_gap_{w}']=bgap; rec[f'bmi_src_{w}']=bsrc
            rec[f'np_{w}']=npick[3] if npick else None; rec[f'np_gap_{w}']=npick[5] if npick else None; rec[f'np_unit_{w}']=npick[4] if npick else None
            if npick: np_gaps.append(npick[5])
            if bgap is not None: bmi_gaps.append(bgap)
        analytic.append(rec)

    # Feasibility matrix, all patient-level IDs remain in memory only.
    criteria=[
      ('A','HF diagnosis + LVEF',lambda r,w:True),('B','A + BMI',lambda r,w:r[f'bmi_{w}'] is not None),
      ('C','B + BNP',lambda r,w:False),('D','B + NT-proBNP',lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None),
      ('E','B + either BNP or NT-proBNP',lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None),
      ('F',"E + E/e'",lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None and r['ee'] is not None),
      ('G','E + LAVI',lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None and r['lavi'] is not None),
      ('H','E + RVSP/PASP',lambda r,w:False),('I','E + TR velocity',lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None and r['trv'] is not None),
      ('J','E + LVMI',lambda r,w:False),
      ('K',"BMI + NP + LVEF + E/e'",lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None and r['ee'] is not None),
      ('L','BMI + NP + LVEF + LAVI',lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None and r['lavi'] is not None),
      ('M','BMI + NP + LVEF + RVSP/PASP',lambda r,w:False),
      ('N','BMI + NP + LVEF + >=2 Echo burden variables',lambda r,w:r[f'bmi_{w}'] is not None and r[f'np_{w}'] is not None and sum(x is not None for x in (r['ee'],r['lavi'],r['trv']))>=2),
      ('O',"BMI + NP + LVEF + E/e' + LAVI + RVSP/PASP",lambda r,w:False),]
    matrix=[]
    for w in WINDOWS:
      for ph in ('All','HFpEF','HFmrEF','HFrEF'):
       base=[r for r in analytic if ph=='All' or r['phenotype']==ph]
       for code,label,fn in criteria:
        rows=[r for r in base if fn(r,w)]
        matrix.append({'window_hours':w,'HF_type':ph,'criterion_code':code,'criterion':label,'n_patients':len(rows),'n_echo_studies':len(rows),
          'median_BMI':quant([r[f'bmi_{w}'] for r in rows],.5),'median_NP':quant([r[f'np_{w}'] for r in rows],.5),'median_age':quant([r['age'] for r in rows],.5)})
    def write_csv(path,rows,fields=None):
      path.parent.mkdir(parents=True,exist_ok=True)
      if fields is None: fields=list(rows[0]) if rows else []
      with open(path,'w',newline='',encoding='utf-8') as f:
       q=csv.DictWriter(f,fieldnames=fields); q.writeheader(); q.writerows(rows)
    write_csv(a.project_dir/'outputs/tables/feasibility_matrix.csv',matrix)
    write_csv(a.project_dir/'outputs/logs/outlier_audit.csv',[{'variable':x[0],'unit':x[1],'value':x[2],'flag':x[3]} for x in outliers])

    # Aggregate echo dictionary/mapping.
    echo_rows=[]
    for (tt,n,d,u),q in sorted(variants.items()):
      s=summary(q['values']); echo_rows.append({'domain':'echo','source_schema':'MIMIC-IV-Echo','source_table':'structured-measurement.csv.gz','source_field':n,
       'itemid_if_applicable':'','standard_name':'candidate_unharmonized','unit':u,'n_nonmissing':q['nonmissing'],'n_subjects':len(q['subjects']),
       'missing_rate':round(1-q['nonmissing']/q['rows'],6),'notes':f"test_type={tt}; description={d}; studies={len(q['studies'])}; median={s['median']}; IQR={s['q1']}–{s['q3']}; p01={s['p01']}; p99={s['p99']}"})
    np_rows=[]
    for assay in ('NT-proBNP','BNP'):
      vals=[v for s in labs.values() for _,v,_ in s.get(assay,[])]; ss=summary(vals)
      np_rows.append({'assay':assay,'itemid':'50963' if assay=='NT-proBNP' else 'unavailable','label':'NTproBNP' if assay=='NT-proBNP' else 'not found',
       'fluid':'Blood' if assay=='NT-proBNP' else '','category':'Chemistry' if assay=='NT-proBNP' else '','units':'; '.join(f'{k} (n={v})' for k,v in lab_units[assay].items()),
       'n':len(vals),'patients':len(lab_subjects[assay]),'median':ss['median'],'q1':ss['q1'],'q3':ss['q3'],'p01':ss['p01'],'p99':ss['p99'],
       'first_date':min(lab_dates[assay]).isoformat() if lab_dates[assay] else '', 'last_date':max(lab_dates[assay]).isoformat() if lab_dates[assay] else ''})
    write_csv(a.project_dir/'outputs/tables/np_inventory.csv',np_rows)
    clinical_dict=[
      {'domain':'laboratory','source_schema':'hosp','source_table':'labevents.csv.gz','source_field':'valuenum','itemid_if_applicable':x['itemid'],'standard_name':x['assay'],'unit':x['units'],'n_nonmissing':x['n'],'n_subjects':x['patients'],'missing_rate':'cohort-dependent','notes':x['label']} for x in np_rows]
    clinical_dict += [
      {'domain':'anthropometry','source_schema':'hosp','source_table':'omr.csv.gz','source_field':'result_value','itemid_if_applicable':'','standard_name':name,'unit':unit,'n_nonmissing':omr_counts.get(name,0),'n_subjects':'not separately exported','missing_rate':'cohort-dependent','notes':'actual result_name; closest-to-Echo hierarchy'}
      for name,unit in [('BMI (kg/m2)','kg/m2'),('BMI','as recorded'),('Weight (Lbs)','lb'),('Weight','as recorded'),('Height (Inches)','in'),('Height','as recorded')]
    ]
    clinical_dict += [
      {'domain':d,'source_schema':s,'source_table':t,'source_field':f,'itemid_if_applicable':i,'standard_name':n,'unit':u,'n_nonmissing':'not computed in phase 1','n_subjects':'cohort-dependent','missing_rate':'cohort-dependent','notes':note}
      for d,s,t,f,i,n,u,note in [
       ('demographics','hosp','patients.csv.gz','anchor_age','','age','years','derived at Echo from anchor age/year'),
       ('demographics','hosp','patients.csv.gz','gender','','sex','','actual field'),
       ('demographics','hosp','admissions.csv.gz','race','','race_ethnicity','','actual field'),
       ('diagnosis','hosp','diagnoses_icd.csv.gz','icd_code','','heart_failure','','ICD-9 428* or ICD-10 I50*'),
       ('laboratory','hosp','labevents.csv.gz','valuenum','50912','creatinine','mg/dL','actual item dictionary mapping'),
       ('laboratory','hosp','labevents.csv.gz','valuenum','50983','sodium','mEq/L','actual item dictionary mapping'),
       ('laboratory','hosp','labevents.csv.gz','valuenum','51222','hemoglobin','g/dL','actual item dictionary mapping'),
       ('laboratory','hosp','labevents.csv.gz','valuenum','50862','albumin','g/dL','actual item dictionary mapping'),
       ('laboratory','hosp','labevents.csv.gz','valuenum','50931','glucose','mg/dL','actual item dictionary mapping'),
       ('laboratory','hosp','labevents.csv.gz','valuenum','50852','hba1c','%','actual item dictionary mapping'),
       ('derived','none','not present','not present','','egfr','','not assumed present; CKD-EPI 2021 planned'),
      ]]
    write_csv(a.project_dir/'data/data_dictionary.csv',echo_rows+clinical_dict)
    counts=Counter(r['phenotype'] for r in analytic)
    timing={'np_gap_hours':summary(np_gaps),'bmi_gap_hours':summary(bmi_gaps)}
    result={'n_structured_tte_studies':len(echo),'n_structured_echo_subjects':len(echo_subjects),'n_hf_index_patients':len(analytic),'hf_phenotypes':dict(counts),
      'np_inventory':np_rows,'timing':timing,'omr_candidate_counts':dict(omr_counts),'matrix':matrix}
    (a.work_dir/'aggregate_results.json').write_text(json.dumps(result,indent=2,default=str),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='matrix'},indent=2,default=str))

if __name__=='__main__': main()
