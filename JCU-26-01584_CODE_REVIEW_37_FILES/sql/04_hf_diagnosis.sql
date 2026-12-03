SELECT DISTINCT subject_id, hadm_id
FROM diagnoses_icd
WHERE (icd_version=9 AND starts_with(replace(icd_code,'.',''),'428'))
   OR (icd_version=10 AND starts_with(upper(replace(icd_code,'.','')),'I50'));
