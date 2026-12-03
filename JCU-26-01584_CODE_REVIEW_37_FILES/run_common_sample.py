"""Release adapter for the historical 907-case analysis."""
import argparse
import pickle
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    import make_phase2 as p2
    import pandas as pd
    KNOTS = [20.135, 26.7, 32.2, 47.1]
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    with args.input.open('rb') as handle:
        d = p2.base_df(pickle.load(handle), 72)
    common_cols=['bmi','ntprobnp','ee','tr_velocity','la_volume','age','sex','egfr','af','hf_group','height_cm']
    common=d[d.hf_group.isin(['HFpEF','HFrEF'])].dropna(subset=common_cols).copy()
    common=common[(common.ntprobnp>0)&common.bmi.between(10,80)&common.egfr.gt(0)&common.ee.gt(0)&common.tr_velocity.between(.5,8)&common.la_volume.gt(0)]
    assert len(common)==common.subject_id.nunique()==common.measurement_id.nunique()
    assert len(common)==907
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

if __name__ == '__main__':
    main()
