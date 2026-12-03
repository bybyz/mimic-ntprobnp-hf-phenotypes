# Protected execution workflow

Use credentialed MIMIC-IV 3.1 and MIMIC-IV-Echo 1.0.1 structured measurements. The Echo directory argument selects the local export. The extractor does not download data or infer a release from the filename. Historical runs used Echo 1.0. Create the environment from environment.yml. Use absolute paths for the protected input and output arguments. Run these commands from the repository root. Angle brackets denote paths supplied by the operator.

```sh
python src/phase2_data.py --mimic-zip "<archive>" --echo-dir "<echo-export-directory>" --out "<protected>/work/phase2/analysis.pkl"
python make_phase2.py --input "<protected>/work/phase2/analysis.pkl" --project-dir "<protected>/outputs/project"
python make_phase3.py --input "<protected>/work/phase2/analysis.pkl" --project-dir "<protected>/outputs/project"
python run_common_sample.py --input "<protected>/work/phase2/analysis.pkl" --output-dir "<protected>/revision"
```

Phase 3 reuses the Phase 2 knot file. The common-sample adapter retains the historical selection, model fits and contrasts. Only load locally generated trusted pickle inputs.

historical/build_phase15.py is preserved as evidence of the original combined analysis and manuscript build. Use run_common_sample.py to run the analysis without the old manuscript files. historical/r1_limited_validation.py documents the historical LVEF and direct HC3 contrast implementation. It reads JCU_MIMIC_SOURCE and JCU_ECHO_SOURCE and expects the original directory tree and comparison artifacts. It is a provenance source and is outside the runnable commands above. See ANALYSIS_TO_CODE_MAP.csv for coverage and EXTRACTION_PIPELINE_PROVENANCE.md for the file route.
