-- One eligible in-admission TTE per patient, closest to admission.
SELECT * EXCLUDE(rn) FROM (
 SELECT e.*,a.hadm_id,
 row_number() OVER(PARTITION BY e.subject_id ORDER BY abs(epoch(e.echo_time-a.admittime)),e.echo_time) rn
 FROM eligible_tte e JOIN hf_admissions a USING(subject_id)
 WHERE e.echo_time BETWEEN a.admittime AND a.dischtime AND e.lvef IS NOT NULL
) WHERE rn=1;
