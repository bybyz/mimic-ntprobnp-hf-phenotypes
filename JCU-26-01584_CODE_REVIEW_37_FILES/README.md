# JCU-26-01584 analysis code candidate

This candidate documents the BMI–NT-proBNP analysis for MIMIC-IV 3.1 and MIMIC-IV-Echo 1.0.1 (DOI 10.13026/307c-mr50). The historical analysis used Echo 1.0. The authors confirmed unchanged model inputs against 1.0.1. Use individually authorized access and keep all patient-level inputs and outputs within a protected environment outside the Git worktree.

- [Execution commands and prerequisites](REPRODUCTION_WORKFLOW.md)
- [Extraction provenance](EXTRACTION_PIPELINE_PROVENANCE.md)
- [Analysis and figure mapping](ANALYSIS_TO_CODE_MAP.csv)
- [Conda environment](environment.yml)

The historical sources are evidence of the original workflow. The common-sample CLI and the path-configurable R1 copy are release adaptations. The source SVG for the graphical abstract is under figures/. Some final figure export steps remain unverified. This candidate does not include a patient-level reproduction run.
