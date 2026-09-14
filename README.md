# AI-MicroBMT Analysis Artifact

This repository reproduces the logged-result analyses used in the JPDC manuscript:

> **Deployment-Aware Benchmarking of Commercial Edge AI Accelerator Stacks**

It consumes the compact measurement CSVs in `data/` and regenerates the paper's activation-, resolution-, scenario-, and fixed-concurrency analyses, the object-detection instantiation, component scores \(S_1\)--\(S_8\), and profile-specific UDS results.

The public JPDC companion is **[kinsingo/AI-MicroBMT-Analysis](https://github.com/kinsingo/AI-MicroBMT-Analysis)**, the repository cited in the submitted `MicroBMT.pdf`. The framework remains named **AI-MicroBMT**; the paper title above is from the submitted PDF. The earlier [AI-MicroBMT repository](https://github.com/kinsingo/AI-MicroBMT) contains the PACT preparation workflow and historical deployment examples.

This repository runs the **logged-result analysis** without accelerator hardware. Collecting new measurements requires the external AI-BMT application and the relevant vendor SDKs. See the [Evaluation Guide — Raw Data Collection](#evaluation-guide--raw-data-collection), [deployment references](docs/DEPLOYMENT_REFERENCES.md), and [submitted-paper review](docs/RELEASE_REVIEW.md) for the available material and remaining provenance limits.

## Start here

- **Reproduce the paper:** follow [Quick start](#quick-start); the compact inputs are already included.
- **Collect new measurements:** follow the [evaluation guide](docs/EVALUATION_GUIDE.md).
- **Inspect the evidence:** see the [figure/table map](#what-is-reproduced), [data contract](data/README.md), and [verification report](artifacts/audits/verification_report.md).
- **Understand the earlier artifact:** see [Relationship to the PACT preparation repository](#relationship-to-the-pact-preparation-repository).

## Quick start

Python 3.11 or newer is required. The release was validated with Python 3.14.2 and the exact package versions in `requirements-lock.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python scripts/reproduce_all.py --clean
python scripts/verify_artifacts.py
python -m pytest
```

On Windows PowerShell, replace the activation command with:

```powershell
.venv\Scripts\Activate.ps1
```

Successful verification ends with:

```text
AI-MicroBMT artifact verification: PASS
```

The analysis itself performs no network access. Network access is needed only if the Python packages are not already cached when installing the environment.

## What is reproduced

The submitted manuscript contains eight Figures and eight Tables. Five Figures and five Tables are derived from logged results and are reproduced here. Conceptual diagrams, the literature-comparison Table, the UDS-definition Table, and the manually curated device/software-specification Table are outside the executable analysis scope. In the submitted PDF, the rows below correspond to Figures 4–8 and Tables 4, 5, 7, 8, and 6, respectively.

| Manuscript result | Inputs | Implementation | Output | Validation |
|---|---|---|---|---|
| `fig:activation_speedup` | MobileNet/ResNet activation Single-Stream logs | `classification.py` | `artifacts/figures/activation_speedup_comparison.png` | numeric data, panel structure, and 2261×2355 publication dimensions |
| `fig:activation_accuracy` | same activation logs | `classification.py` | `artifacts/figures/combined_accuracy_analysis.png` | numeric data, heatmap structure, and 2262×2356 publication dimensions |
| `fig:resolution_scaling_combined` | classification resolution Single-Stream/Offline logs | `classification.py` | `artifacts/figures/resolution_scaling_combined.pdf` | exact single-column render SHA-256 |
| `fig:classification_fixed_n_224` | classification resolution Single/Multi/Offline logs | `concurrency.py`, `fixed_n_figure.py` | `artifacts/figures/classification_fixed_n_224.pdf` | exact single-column render SHA-256 |
| `fig:combined_radar_chart_log10` | 20-model detection Single-Stream/Offline logs | `detection_radar.py` | `artifacts/figures/combined_radar_chart_log10_single_column.png` | numeric data, missing-value policy, 20 axes, six targets, and 4320×2423 dimensions |
| `tab:case_breakdown_67` | 67-model classification base suite | `classification.py` | `artifacts/tables/case_breakdown_67.{csv,tex}` | exact counts and denominator |
| `tab:scenario_dependence` | strict common classification set | `classification.py` | `artifacts/tables/scenario_dependence.{csv,tex}` | full-precision medians and display rounding |
| `tab:uds_subscores_summary` | classification base/resolution/fixed-\(N\) logs and metadata | `base_scores.py`, `concurrency.py`, `uds.py` | `artifacts/tables/uds_subscores_summary.{csv,tex}` | manuscript \(S_1\)--\(S_8\) values and N/A policy |
| `tab:uds_winner_summary` | components and declared profiles | `uds.py`, `tables.py` | `artifacts/tables/uds_winner_summary.{csv,tex}` | weights, candidate cohort, winners, and scores |
| `tab:det_case_summary` | detection base/fixed-\(N\) logs | `concurrency.py`, `tables.py` | `artifacts/tables/det_case_summary.{csv,tex}` | exact component values and C1--C4 counts |

Plot-data CSVs, inclusion/exclusion lists, source-line provenance, missing-deployment records, and score decompositions are retained under `artifacts/audits/` and `artifacts/derived/`.

The resolution and fixed-concurrency PDFs use the CAS manuscript's **83.737 mm single-column width**. Include them inside `figure` with `\includegraphics[width=\columnwidth]{...}`. Their 2×3 panels and plotted values are retained; main text is 6–7.5 pt at that width. A three-column legend, wrapped y-axis labels, and shared x-axis label reserve more space for the curves. PNG previews are exported at 300 dpi. The [typography review](expected/typography_review/single_column_typography_review.md) and companion PDF are historical snapshots stored outside `artifacts/`, so `--clean` preserves them.

## Important manuscript consistency note

Table 5 (`tab:scenario_dependence`) uses the **56-model strict common set** containing matched Single-Stream and Offline measurements for the Apple M4 CPU reference and all six accelerator stacks. Section 4.2.2 on page 9 of the submitted PDF introduces these results using the 67-model suite without identifying the subset. The current Table 5 caption does not state a model count.

The pipeline intentionally reproduces the displayed values and records all 56 included and 11 excluded models in:

- `artifacts/audits/scenario_model_membership.csv`
- `artifacts/audits/scenario_dependence_audit.json`

The manuscript discussion and caption should explicitly identify the 56-model common set. The repository preserves the displayed numerical results and discloses this remaining manuscript ambiguity. The [review](docs/RELEASE_REVIEW.md) also reconciles the paper's 2,440 measurements with the 2,608 rows retained here.

## Analysis declaration

All release-defining thresholds, subsets, fixed-\(N\) levels, profile weights, and candidate cohorts are recorded in `config/paper.json`.

The canonical feasibility gate is:

- Single-Stream speedup threshold \(\theta=1\)
- maximum relative quality drop \(\tau_{\mathrm{acc}}=4\%\)
- minimum absolute task quality \(A_{\min}=15\%\)

The final components are:

- \(S_1\): gate-feasible base-suite coverage
- \(S_2\): Single-Stream latency efficiency
- \(S_3\): resolution robustness of Offline-to-Single-Stream gain
- \(S_4\): task-quality retention
- \(S_5\): Offline throughput gain
- \(S_6\): fixed-\(N\) parallel efficiency
- \(S_7\): optional peak-compute efficiency metadata term
- \(S_8\): optional power-efficiency metadata term

Classification \(S_6\) uses MobileNetV2, ResNet-50, and ResNet-101 at 224×224 with \(N\in\{2,3,4,8\}\), giving 84 intended cells across seven stacks. Detection \(S_6\) uses five declared YOLO workloads at 640×640, giving 120 cells across six evaluated stacks; QCS6490 detection is NE rather than zero.

The primary result is the decomposed component vector. Aggregate UDS values are conditioned on a declared weight profile and candidate cohort; they are not universal hardware rankings.

## S7/S8 metadata limitation

Unlike \(S_1\)--\(S_6\), \(S_7\) and \(S_8\) require device metadata. `data/metadata/hardware.csv` records the value, unit, precision, power basis, inclusion rule, and source reference used by the paper.

- NPU peak values use vendor-reported INT8 TOPS, while the evaluated RTX path uses FP32 TFLOPS.
- Power values are vendor TDP, maximum board power, or an upper operating-range bound, not measured task energy.
- Apple M4 ANE retains the reported 38 TOPS only as context. Its precision/path attribution and an ANE-only comparable power value are unavailable, so its \(S_7\) and \(S_8\) are N/A and it is excluded from the paired Base/Extended winner comparison.

These optional terms should therefore be interpreted as declared metadata sensitivity terms.

## Data contract and missing values

The 38 measurement CSVs are byte-identical copies of the compact logged-result inputs used by the analyses. `data/manifest.csv` records each original logical source, public path, row count, schema, and SHA-256. See `data/README.md` for the complete schema and units.

The pipeline distinguishes:

- measured numeric zero;
- missing deployment/result;
- failed gate outcome;
- NE (workflow not evaluated);
- N/A (optional metadata unavailable).

They are never interchangeable. In particular, missing detection radar measurements stay blank in the numeric CSVs and are mapped to the radial origin only during rendering. Missing Offline values are never replaced with Single-Stream-derived throughput.

Raw exports containing submitter details, e-mail addresses, timestamps, system logs, local paths, vendor runtime/compiler code, model binaries, and datasets are not included. `data/manifest.csv` describes compact files; `artifacts/audits/run_manifest.json` describes an analysis run. Neither is a complete historical per-device execution manifest.

## Evaluation Guide — Raw Data Collection

The included CSVs are sufficient for paper-result reproduction. To measure hardware for a new campaign:

1. Obtain the AI-BMT application and user manual from [ai-bmt.com](https://www.ai-bmt.com/) or the [manual repository](https://github.com/kinsingo/SNU_BMT_DOCX).
2. Prepare the classification or detection models and datasets, then configure the vendor deployment path and record its versions and artifact identifiers.
3. Follow the JPDC protocol for warmup, task quality, Single-Stream, Offline, and requested fixed-\(N\) measurements. Keep the matching CPU reference and failed/unevaluated outcomes.
4. Export results privately, project only the required fields into the [compact schemas](data/README.md), and record provenance for the new campaign.
5. Adapt the analysis in a separate copy or branch; the paper manifest and golden values deliberately reject changed inputs.

The **[full evaluation guide](docs/EVALUATION_GUIDE.md)** gives the dataset sizes, warmup counts, subset definitions, field mapping, and validation steps. **[Deployment references](docs/DEPLOYMENT_REFERENCES.md)** identify historical examples and the external HAL/SDK dependencies. These dependencies are not installed by the analysis quick start.

## Relationship to the PACT preparation repository

The earlier repository's acquisition workflow and accelerator examples are useful references. Its analysis defaults describe an earlier study and cannot replace the JPDC configuration.

| Topic | Earlier AI-MicroBMT artifact | This JPDC artifact |
|---|---|---|
| Components | S1–S7 | S1–S8, including measured fixed-\(N\) efficiency as S6 |
| Optional metadata | S6 peak compute; S7 power | S7 peak compute; S8 power; explicit N/A exclusions |
| Scenarios and tasks | Legacy classification-oriented conversion/analysis | Classification and detection; matched Single-Stream, Offline, and fixed-\(N\) evidence |
| Data import | `convert_and_evaluate.py` writes legacy variant folders | Frozen compact CSV contracts and SHA-256 manifest |
| Reproduction | Individual scripts and editable defaults | One reproduction command, paper declaration, golden checks, and tests |

The legacy converter treats non-Single-Stream scenarios as Offline and lacks the JPDC detection/fixed-\(N\) schema. Do not use it to convert this campaign's Multi-Stream or detection records. This repository links the useful acquisition references and documents a JPDC-specific export workflow instead of importing that converter or its seven-component score outputs.

## Repository layout

```text
AI-MicroBMT-Analysis/
├── README.md
├── config/paper.json
├── docs/
│   ├── EVALUATION_GUIDE.md
│   ├── DEPLOYMENT_REFERENCES.md
│   └── RELEASE_REVIEW.md
├── data/
│   ├── manifest.csv
│   ├── classification/
│   ├── detection/
│   └── metadata/hardware.csv
├── expected/
│   ├── manuscript_values.json
│   └── checksums.sha256
├── src/microbmt_analysis/
├── scripts/
│   ├── reproduce_all.py
│   └── verify_artifacts.py
├── artifacts/
│   ├── figures/
│   ├── tables/
│   ├── audits/
│   └── derived/
└── tests/
```

`scripts/reproduce_all.py --clean` deletes and recreates only this repository's `artifacts/` subdirectories. It never changes `data/`, `expected/`, the manuscript, or any parent directory.

## Verification policy

`scripts/verify_artifacts.py` checks:

1. all 38 input hashes, schemas, row counts, and hardware metadata rows;
2. the five Figure and five Table contracts in `expected/manuscript_values.json`;
3. exact SHA-256 for the resolution and fixed-\(N\) PDFs;
4. underlying numeric data and publication dimensions for activation and radar PNGs, whose historical final renderers were not present in the source workspace;
5. \(S_1\)--\(S_8\), UDS weights, candidate cohorts, winners, N/A/NE policies, and C1--C4 denominators;
6. the 56-model scenario common set and disclosure of the manuscript's broader 67-model context;
7. absence of personal identifiers, credential-like assignments, and absolute user paths.

Binary image hashes can change across Matplotlib/font environments even when all plotted values are identical. Therefore only the two PDFs already known to be deterministic are enforced by byte hash; the other Figures use numeric and structural golden checks.

## Reusing the code with new logs

The default configuration is frozen for exact paper reproduction. Replacing data files will make the manifest and manuscript-golden checks fail by design. For a new campaign:

1. place schema-compatible compact results in a separate branch or copy;
2. regenerate `data/manifest.csv` with documented provenance;
3. update `config/paper.json` before interpreting subset-conditioned scores;
4. retain NA/NE/failure distinctions;
5. create a new expected-result snapshot rather than overwriting the paper snapshot.

Do not compare \(S_3\) or \(S_6\) values from different workload subsets as if they were workload-independent rankings.

## Citation and license

Citation metadata in [CITATION.cff](CITATION.cff) matches the submitted PDF's title and author order. It identifies an unpublished JPDC submission and does not claim an assigned DOI or archived release. Record the commit used for a reproduction with `git rev-parse HEAD`.

The repository is publicly viewable. The current [code terms](LICENSE) and [data terms](DATA_LICENSE.md) retain all rights reserved; public visibility alone does not establish an open-source or open-data license. External datasets, models, the AI-BMT application, and vendor SDKs have their own terms.
