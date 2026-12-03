# Extraction pipeline

The historical file route uses MIMIC-IV 3.1 and MIMIC-IV-Echo 1.0. The archive and the structured echo export are required inputs. The distributed src/phase2_data.py selects one eligible index TTE per patient, links BMI, NT-proBNP and creatinine within ±24/48/72 hours, derives the LVEF groups and writes the protected analysis input. The historical relative input was work/phase2/analysis.pkl.

make_phase2.py and make_phase3.py read that input. The SQL files are historical auxiliary templates. sql/07_analysis_dataset.sql assumes an externally supplied relation called securely_staged_index_cohort. Its producer was not verified and the file-based workflow does not depend on it.
