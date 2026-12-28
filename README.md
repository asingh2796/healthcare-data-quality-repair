# Prioritizing Healthcare Data Quality Repairs Beyond Probability Recalibration

Reproducibility materials for **Prioritizing Healthcare Data Quality Repairs Beyond Probability Recalibration: A Simulation Study Across Four Public Clinical Prediction Datasets**.

Author: Arushi S, independent researcher.

## Study

This exploratory retrospective simulation examines how different healthcare data quality failures affect discrimination, probability accuracy and calibration across four public prediction tasks (61,900 records). It compares data quality effects by fault mechanism, exposure stage and severity and evaluates whether targeted known-source remediation provides benefit beyond probability recalibration. The validation gate tests cost-constrained repair under illustrative costs. Fixed-model comparisons isolate source repair from model switching. All experiments belong to the same study.

The analysis does not measure actual hospital costs, clinical harm, or prospective clinical efficacy. The data are not assumed to be error-free. Faults and repairs are simulated; alternate observed measurement definitions are not adjudicated errors. The analyses share the same fixed record splits and are exploratory, not an independent prospective confirmation.

## Quick start

Python **3.12** is recommended; the author reproduced the study on Windows with Python 3.12.10. Pinned dependencies are in `requirements.txt`.

From the repository root, create a virtual environment and install the dependencies. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_study.py --reference-only
```

On macOS/Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_study.py --reference-only
```

The `--reference-only` option is a quick, data-free reproducibility check: it rebuilds the numbered manuscript and supplementary tables and figures from the archived author-generated aggregate outputs, and writes them under `generated_exhibits/`. The included `exhibits/` directory contains the exact displayed manuscript tables and figure files; it also includes the original supplementary reliability plots embedded in the manuscript. Plots regenerated from the archived author output may have small rendering differences across environments.

To run **the full analysis** from the source datasets (including all stress tests, repair decisions, fixed-model comparisons and diagnostics):

```powershell
.\.venv\Scripts\python.exe run_study.py
```

Or on macOS/Linux:

```bash
.venv/bin/python run_study.py
```

The pipeline downloads the source files from their providers, verifies SHA-256 hashes, constructs the four cohorts, runs the model comparisons, generates all aggregate outputs, and rebuilds the exhibits. Runtime depends on hardware and internet connectivity; the exhaustive repair-bundle experiment may take tens of minutes or longer. No raw participant records are distributed. Use `--offline` once all source files are cached, or `--prepare-only` to acquire, verify and check cohort counts without fitting models. Public source changes trigger a hash-check failure rather than silently changing the study. Retain your existing files to reproduce the exact historical snapshot. Do not bypass SSL certificate verification.

## Public data sources

| Dataset | Records | Source |
|---|---:|---|
| Diabetes 130-US Hospitals for Years 1999–2008 | 14,000 | https://doi.org/10.24432/C5230J |
| SUPPORT2 | 9,105 | https://archive.ics.uci.edu/dataset/880/support2 |
| PhysioNet/Computing in Cardiology Challenge 2012, v1.0.0 | 12,000 | https://physionet.org/content/challenge-2012/1.0.0/ |
| NHANES linked mortality, survey cycles 2005–2014 | 26,795 | https://wwwn.cdc.gov/nchs/nhanes/ and https://doi.org/10.15620/cdc:117142 |

The individual source files and hashes are enumerated in `source_hashes_tested.json` and `reference_results/source_manifest.json`. The cohort constructors explicitly define eligibility, variable mappings, partitions and recorded outcomes. Data acquisition code downloads the dependencies from their public sources. Please comply with each provider's data use and citation terms. No third-party dataset is relicensed under MIT.

## Archive contents

| Path | Purpose |
|---|---|
| `run_study.py` | Single portable entry point for the integrated study |
| `DQ_V6_Run.py` and analysis modules | Tested acquisition, cohort preparation, fault simulation, repair and model evaluation code; numerical implementation retained without refactoring |
| `DQ_V6_Followup.py` and `summarize_followup.py` | Fixed-model repair comparisons and held-out calibration diagnostics |
| `DQ_V5_NHANES_Verification.py` | Shared NHANES acquisition and parsing dependency; its standalone pilot analysis is not part of the manuscript |
| `build_aggregate_results.py` | Compute aggregate summaries and figures; verify exact source hashes and core output agreement |
| `build_manuscript_tables.py`, `build_manuscript_figures.py` | Reconstruct numbered tables and figures |
| `reference_results/` | Author-generated, aggregate scenario and diagnostic results, including source manifest |
| `exhibits/` | Exact manuscript and supplementary tables as CSV; six figure images |
| `verification/` | Computational reproduction audits |
| `protocols/` | Dated exploratory design and sensitivity-analysis specifications, retained as originally documented |
| `CITATION.cff`, `LICENSE` | Citation metadata and license for original analysis code |
| `requirements.txt` | Pinned package versions |

Tested internal module names are retained to preserve the executable dependencies; the archive is one release of a single coherent study.

Core analysis outputs contain 14,708 scenario-summary CSV rows. The fixed-model and calibration diagnostic outputs contain 5,832 rows. The source-file manifest contains 58 matching SHA-256 hashes. No participant identifiers, records, fitted patient-level predictions, passwords or employer data are included. The archived outputs were checked against the reference computation. Reproduction checks concern the same study and do not constitute external validation.

## License and citation

Original research software is licensed under MIT; see `LICENSE`. Third-party datasets, trademarks, and source-provider terms are not covered by that license. Cite the relevant version-specific archive DOI when available, as well as the original data sources. A DOI and repository link should be added to citation metadata after archival publication.
