#!/usr/bin/env python3
"""Build protected one-row-per-patient Phase-2 dataset from frozen Phase-1 rules."""
from __future__ import annotations
import argparse,csv,gzip,io,math,pickle,statistics,zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

WINDOWS=(24,48,72); ECHO_FIELDS={'lvef','lvef_upper','biplane_lvef','lvef_3d','mean_E_to_eprime','e_e_prime','la_vol','body_surface_area','tr_velocity'}
LAB={'50963':'ntprobnp','50912':'creatinine'}
def dt(x):
 try:return datetime.fromisoformat(x) if x else None
 except:return None
def num(x):
 try:return float(x)
 except:return None
def zr(z,short): return csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=z.open('mimic-iv-3.1/'+short)),encoding='utf-8-sig',newline=''))
def closest(xs,t,h):
 a=[]
 for q,v,u in xs:
  d=(q-t).total_seconds()/3600
  if abs(d)<=h:a.append((abs(d),0 if d<=0 else 1,q,v,u,d))
 return min(a,default=None)
def egfr(scr,age,sex):
 if not(scr and scr>0 and age and age>=18):return None
 female=str(sex).upper()=='F'; k=.7 if female else .9; alpha=-.241 if female else -.302
 return 142*(min(scr/k,1)**alpha)*(max(scr/k,1)**-1.2)*(.9938**age)*(1.012 if female else 1)
def main():
 p=argparse.ArgumentParser();p.add_argument('--mimic-zip',type=Path,required=True);p.add_argument('--echo-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
 echo={}
 with gzip.open(a.echo_dir/'structured-measurement.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   if r['test_type']!='tte' or r['measurement'] not in ECHO_FIELDS:continue
   e=echo.setdefault(r['measurement_id'],{'subject_id':r['subject_id'],'time':dt(r['measurement_datetime']),'v':{}})
   v=num(r['result'])
   if v is not None:e['v'][r['measurement']]=v
 echo_subjects={x['subject_id'] for x in echo.values()}
 with zipfile.ZipFile(a.mimic_zip) as z:
  patients={r['subject_id']:r for r in zr(z,'hosp/patients.csv.gz') if r['subject_id'] in echo_subjects}
  admissions={}; bysub=defaultdict(list)
  for r in zr(z,'hosp/admissions.csv.gz'):
   if r['subject_id'] in echo_subjects: admissions[r['hadm_id']]=r;bysub[r['subject_id']].append(r)
  hf=set(); af_hadm=set(); dm_hadm=set()
  for r in zr(z,'hosp/diagnoses_icd.csv.gz'):
   if r['subject_id'] not in echo_subjects:continue
   c=r['icd_code'].upper().replace('.','');v=r['icd_version'];h=r['hadm_id']
   if (v=='9' and c.startswith('428')) or (v=='10' and c.startswith('I50')):hf.add(h)
   if (v=='9' and c.startswith('42731')) or (v=='10' and c.startswith('I48')):af_hadm.add(h)
   if (v=='9' and c.startswith('250')) or (v=='10' and c[:3] in {'E08','E09','E10','E11','E12','E13'}):dm_hadm.add(h)
  omr=defaultdict(lambda:defaultdict(list))
  for r in zr(z,'hosp/omr.csv.gz'):
   if r['subject_id'] not in echo_subjects:continue
   t=dt(r['chartdate']);v=num(r['result_value'].split('/')[0].strip());name=r['result_name'].lower()
   if t is None or v is None:continue
   if 'bmi' in name:omr[r['subject_id']]['bmi'].append((t,v,'kg/m2'))
   elif 'weight' in name:omr[r['subject_id']]['weight'].append((t,v,'lb' if 'lbs' in name else 'unknown'))
   elif 'height' in name:omr[r['subject_id']]['height'].append((t,v,'in' if 'inches' in name else 'unknown'))
  labs=defaultdict(lambda:defaultdict(list))
  for r in zr(z,'hosp/labevents.csv.gz'):
   if r['itemid'] not in LAB or r['subject_id'] not in echo_subjects:continue
   t=dt(r['charttime']);v=num(r['valuenum'])
   if t and v is not None:labs[r['subject_id']][LAB[r['itemid']]].append((t,v,r['valueuom']))
 # eligible index echo
 cand=[]
 for mid,e in echo.items():
  v=e['v']; ef=None;src=None
  for k in ('biplane_lvef','lvef_3d'):
   if k in v:ef=v[k];src=k;break
  if ef is None and 'lvef' in v:
   lo=v['lvef'];hi=v.get('lvef_upper');ef=(lo+hi)/2 if hi is not None and hi>=lo else lo;src='range_midpoint' if hi is not None and hi>=lo else 'lvef'
  e['ef']=ef;e['ef_source']=src
  if e['time'] is None or ef is None:continue
  for ad in bysub[e['subject_id']]:
   if ad['hadm_id'] not in hf:continue
   aa,dd=dt(ad['admittime']),dt(ad['dischtime'])
   if aa and dd and aa<=e['time']<=dd:cand.append((abs((e['time']-aa).total_seconds()),e['time'],e['subject_id'],mid,ad['hadm_id']))
 chosen={}
 for x in sorted(cand):chosen.setdefault(x[2],x)
 rows=[]
 for sid,x in chosen.items():
  _,_,_,mid,hadm=x;e=echo[mid];v=e['v'];p=patients[sid];age=float(p['anchor_age'])+e['time'].year-float(p['anchor_year']);sex=p['gender'];ph='HFrEF' if e['ef']<=40 else ('HFmrEF' if e['ef']<50 else 'HFpEF')
  hs=[]
  for _,h,u in omr[sid]['height']:
   cm=h*2.54 if u=='in' else h
   if 120<=cm<=220:hs.append(cm)
  height=statistics.median(hs) if hs else None
  base={'subject_id':sid,'hadm_id':hadm,'measurement_id':mid,'echo_time':e['time'],'lvef':e['ef'],'ef_source':e['ef_source'],'hf_group':ph,'age':age,'sex':sex,'anchor_year_group':p.get('anchor_year_group'),'af':int(hadm in af_hadm),'diabetes':int(hadm in dm_hadm),'dod':dt(p.get('dod')),'dischtime':dt(admissions[hadm].get('dischtime')),'hospital_expire_flag':int(admissions[hadm].get('hospital_expire_flag') or 0),
   'ee':v.get('mean_E_to_eprime',v.get('e_e_prime')),'tr_velocity':v.get('tr_velocity'),'la_volume':v.get('la_vol'),'bsa':v.get('body_surface_area'),'lavi':v.get('la_vol')/v.get('body_surface_area') if v.get('la_vol') is not None and v.get('body_surface_area',0)>0 else None,'height_cm':height}
  ad=admissions[hadm];adm_t=dt(ad['admittime']);dis_t=dt(ad['dischtime']);weights=[]
  for wt,wv,wu in omr[sid]['weight']:
   kg=wv*.45359237 if wu=='lb' else wv
   if 30<=kg<=300:weights.append((wt,kg))
  in_hosp=sorted((wt,kg) for wt,kg in weights if adm_t and dis_t and adm_t.date()<=wt.date()<=dis_t.date())
  first_kg=in_hosp[0][1] if in_hosp else None
  admission_candidates=sorted((abs((wt-adm_t).total_seconds()),kg) for wt,kg in weights if adm_t and abs((wt-adm_t).total_seconds())<=86400)
  admission_kg=admission_candidates[0][1] if admission_candidates else None
  closest_weight=closest([(wt,kg,'kg') for wt,kg in weights],e['time'],72)
  base.update({'first_hospital_weight_bmi':first_kg/(height/100)**2 if first_kg and height else None,'admission_weight_bmi':admission_kg/(height/100)**2 if admission_kg and height else None,'closest_weight_bmi':closest_weight[3]/(height/100)**2 if closest_weight and height else None})
  for w in WINDOWS:
   npv=closest(labs[sid]['ntprobnp'],e['time'],w);cr=closest(labs[sid]['creatinine'],e['time'],w);bp=closest(omr[sid]['bmi'],e['time'],w);wp=closest(omr[sid]['weight'],e['time'],w)
   bmi=None;bgap=None;bsrc=None
   if bp and 10<=bp[3]<=80:bmi=bp[3];bgap=bp[5];bsrc='recorded'
   elif wp and height:
    kg=wp[3]*.45359237 if wp[4]=='lb' else wp[3];q=kg/(height/100)**2
    if 10<=q<=80:bmi=q;bgap=wp[5];bsrc='derived'
   base.update({f'bmi_{w}':bmi,f'bmi_gap_{w}':bgap,f'bmi_source_{w}':bsrc,f'ntprobnp_{w}':npv[3] if npv else None,f'np_gap_{w}':npv[5] if npv else None,f'np_unit_{w}':npv[4] if npv else None,f'creatinine_{w}':cr[3] if cr else None,f'egfr_{w}':egfr(cr[3],age,sex) if cr else None})
  rows.append(base)
 with open(a.out,'wb') as f:pickle.dump(rows,f)
 print({'rows':len(rows),'unique_subjects':len({r['subject_id'] for r in rows}),'output':str(a.out)})
if __name__=='__main__':main()
