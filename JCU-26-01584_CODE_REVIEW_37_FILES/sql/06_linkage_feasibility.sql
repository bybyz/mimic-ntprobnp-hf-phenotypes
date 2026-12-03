-- Exact implementation, including closest-value tie breaking, is in src/feasibility.py.
SELECT window_hours, hf_type, criterion, count(DISTINCT subject_id) AS n_patients
FROM securely_staged_feasibility_flags GROUP BY ALL ORDER BY 1,2,3;
