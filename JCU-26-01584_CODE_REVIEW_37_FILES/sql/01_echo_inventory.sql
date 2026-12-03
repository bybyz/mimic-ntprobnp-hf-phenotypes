SELECT test_type, measurement, measurement_description, unit,
       count(*) AS n_rows, count(result) AS n_nonmissing,
       count(DISTINCT subject_id) AS n_subjects,
       count(DISTINCT measurement_id) AS n_studies
FROM echo_structured GROUP BY ALL ORDER BY test_type, measurement, unit;
