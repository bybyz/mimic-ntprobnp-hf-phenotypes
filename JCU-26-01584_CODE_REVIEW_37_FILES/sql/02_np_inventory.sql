-- Item 50963 was confirmed from the actual laboratory dictionary.
SELECT itemid, valueuom, count(*) AS n, count(DISTINCT subject_id) AS n_subjects,
       median(valuenum) AS median_value, quantile_cont(valuenum,[.01,.25,.75,.99]) AS quantiles
FROM labevents WHERE itemid=50963 AND valuenum IS NOT NULL GROUP BY itemid,valueuom;
