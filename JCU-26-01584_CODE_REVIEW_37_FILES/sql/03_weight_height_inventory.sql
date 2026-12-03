SELECT result_name, count(*) AS n, count(DISTINCT subject_id) AS n_subjects,
       min(chartdate) AS first_date, max(chartdate) AS last_date
FROM omr WHERE regexp_matches(lower(result_name),'height|weight|body mass index|bmi')
GROUP BY result_name ORDER BY n DESC;
