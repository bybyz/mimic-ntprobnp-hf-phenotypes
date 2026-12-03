-- Phase 2 is intentionally not executed. This view excludes unavailable BNP,
-- resting RVSP/PASP, and LVMI and preserves measurement time gaps.
SELECT * FROM securely_staged_index_cohort
WHERE bmi IS NOT NULL AND ntprobnp IS NOT NULL AND lvef IS NOT NULL;
