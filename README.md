# AI-MicroBMT Analysis Artifact

This repository reproduces the logged-result analyses used in the JPDC manuscript:

> **AI-MicroBMT: A Unified Benchmark Tool for Deployment-Aware Performance Characterization of Diverse AI Accelerators**

It consumes the compact measurement CSVs in `data/` and regenerates the paper's activation-, resolution-, scenario-, and fixed-concurrency analyses, the object-detection instantiation, component scores \(S_1\)--\(S_8\), and profile-specific UDS results.

This is an **analysis artifact**, not the benchmark execution framework. It does not download datasets, compile models, invoke vendor SDKs, or rerun inference on hardware.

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

The final manuscript contains eight Figures and eight Tables. Five Figures and five Tables are derived from logged results and are reproduced here. Conceptual diagrams, the literature-comparison Table, the UDS-definition Table, and the manually curated device/software-specification Table are outside this repository's scope.

| Manuscript result | Inputs | Implementation | Output | Validation |
|---|---|---|---|---|
| `fig:activation_speedup` | MobileNet/ResNet activation Single-Stream logs | `classification.py` | `artifacts/figures/activation_speedup_comparison.png` | numeric data, panel structure, and 2261×2355 publication dimensions |
| `fig:activation_accuracy` | same activation logs | `classification.py` | `artifacts/figures/combined_accuracy_analysis.png` | numeric data, heatmap structure, and 2262×2356 publication dimensions |
| `fig:resolution_scaling_combined` | classification resolution Single-Stream/Offline logs | `classification.py` | `artifacts/figures/resolution_scaling_combined.pdf` | exact manuscript SHA-256 |
| `fig:classification_fixed_n_224` | classification resolution Single/Multi/Offline logs | `concurrency.py`, `fixed_n_figure.py` | `artifacts/figures/classification_fixed_n_224.pdf` | exact manuscript SHA-256 |
| `fig:combined_radar_chart_log10` | 20-model detection Single-Stream/Offline logs | `detection_radar.py` | `artifacts/figures/combined_radar_chart_log10_single_column.png` | numeric data, missing-value policy, 20 axes, six targets, and 4320×2423 dimensions |
| `tab:case_breakdown_67` | 67-model classification base suite | `classification.py` | `artifacts/tables/case_breakdown_67.{csv,tex}` | exact counts and denominator |
| `tab:scenario_dependence` | strict common classification set | `classification.py` | `artifacts/tables/scenario_dependence.{csv,tex}` | full-precision medians and display rounding |
| `tab:uds_subscores_summary` | classification base/resolution/fixed-\(N\) logs and metadata | `base_scores.py`, `concurrency.py`, `uds.py` | `artifacts/tables/uds_subscores_summary.{csv,tex}` | manuscript \(S_1\)--\(S_8\) values and N/A policy |
| `tab:uds_winner_summary` | components and declared profiles | `uds.py`, `tables.py` | `artifacts/tables/uds_winner_summary.{csv,tex}` | weights, candidate cohort, winners, and scores |
| `tab:det_case_summary` | detection base/fixed-\(N\) logs | `concurrency.py`, `tables.py` | `artifacts/tables/det_case_summary.{csv,tex}` | exact component values and C1--C4 counts |

Plot-data CSVs, inclusion/exclusion lists, source-line provenance, missing-deployment records, and score decompositions are retained under `artifacts/audits/` and `artifacts/derived/`.

## Important manuscript consistency note

The current manuscript caption for `tab:scenario_dependence` says that its medians are over 67 models. The displayed values actually come from the **56-model strict common set** containing matched Single-Stream and Offline measurements for the Apple M4 CPU reference and all six accelerator stacks.

The pipeline intentionally reproduces the displayed values and records all 56 included and 11 excluded models in:

- `artifacts/audits/scenario_model_membership.csv`
- `artifacts/audits/scenario_dependence_audit.json`

Before public release, the manuscript caption should be changed to describe the 56-model strict common set. This repository does not silently reinterpret missing deployments as zero to manufacture a 67-model median.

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

Raw exports containing submitter details, e-mail addresses, timestamps, system logs, local paths, vendor runtime/compiler code, model binaries, and datasets are not included.

## Repository layout

```text
AI-MicroBMT-Analysis/
├── README.md
├── config/paper.json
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
6. the 56-model scenario common set and explicit 67-caption mismatch disclosure;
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

Citation metadata is provided in `CITATION.cff`. The code and data license still requires author/co-author approval; the current `LICENSE` and `DATA_LICENSE.md` files record that publication decision explicitly. Select the final licenses before making the GitHub repository public.
