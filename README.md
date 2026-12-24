# AI-MicroBMT analysis

This repository reproduces the main evaluation in *Deployment-Aware Benchmarking of Commercial Edge AI Accelerator Stacks*. The 36 measurement CSVs contain 1,591 records covering six classification and three object-detection stacks, including CPU references. The analysis uses one record per device, model and scenario, with each fixed-N request size forming a separate configuration.

## Run

From the repository root, use Python 3.11 or later in a virtual environment. Install the locked dependencies and verify the packaged data, figures and tables.

```bash
python -m pip install -r requirements-lock.txt
python scripts/verify_artifacts.py
```

To regenerate the results, run the following commands in the same environment. The first command replaces `artifacts/revision/` with the outputs from your run. Figure rendering can vary by environment. The verifier checks the underlying measurement coordinates as well as the scores.

```bash
python scripts/reproduce_all.py --clean
python scripts/verify_artifacts.py
python -m pytest
```

The analysis uses only packaged inputs. The [run manifest](artifacts/revision/audits/run_manifest.json) records the software environment.

## Collect measurements on hardware

Start with the guide for the measured device and task. Each guide identifies the inspected adapter, the conversion materials available for that stack, and the runtime or model artifacts to obtain separately. The original measurements are preserved in the [CSV manifest](data/manifest.csv).

| Device | Classification | Detection |
|---|---|---|
| Mobilint-ARIES | [Classification](deployment/aries/classification/README.md) | [Detection](deployment/aries/detection/README.md) |
| DeepX M1 | [Classification](deployment/deepx-m1/classification/README.md) | [Detection](deployment/deepx-m1/detection/README.md) |
| Hailo-8 | [Classification](deployment/hailo-8/classification/README.md) | [Detection](deployment/hailo-8/detection/README.md) |
| Qualcomm QCS6490 | [Classification](deployment/qcs6490/classification/README.md) | — |
| NVIDIA Jetson Orin Nano | [Classification](deployment/jetson-orin-nano/classification/README.md) | — |
| Apple M4 ANE | [Classification](deployment/apple-m4-ane/classification/README.md) | — |

## Read the results

Figure 1 is the authors' schematic of the deployment paths and accelerator organizations. The package includes the [figure used in the manuscript](docs/assets/deployment_paths.png). Figures derived from measurements are listed below.

| Directory within artifacts/revision | Outputs |
|---|---|
| [figures/](artifacts/revision/figures/) | Activation speedup and quality panels, classification fixed-N scaling, detection throughput radar |
| [base_scores/](artifacts/revision/base_scores/) | Matched measurements, main and local-host gate decisions, Appendix case and coverage counts |
| [tables/](artifacts/revision/tables/) | Classification cases, scenario medians, component and profile tables |
| [uds/](artifacts/revision/uds/) | Shared and conditional scores, supports, bounds, vendor peak ratios, top-two decompositions, sensitivity grids and the [post hoc S5/S6 sweep](artifacts/revision/uds/posthoc_profile_sensitivity.csv) |
| [concurrency/](artifacts/revision/concurrency/), [detection_radar/](artifacts/revision/detection_radar/) | Plot coordinates, cell provenance and detection deployment failures |
| [audits/](artifacts/revision/audits/) | Figure source data, environment, artifact hashes and verification reports |

The common gate uses each model's Single-Stream quality and latency on the Apple M4 host CPU. The Appendix switches both fields to the local host. S1 counts feasible models over the full suite. S2 and S3 compare latency and matched mean quality on the common feasible models. S4 compares actual Offline throughputs. S5 uses the intersection with the declared fixed-N suite and the same-stack Single-Stream baseline. For S6, divide each stack's mean Offline throughput by its vendor-reported peak TOPS, then divide by the highest such ratio on the same task and common model set. [Inputs](data/README.md) | [Configuration](config/paper.json) | [Evaluation guide](docs/EVALUATION_GUIDE.md)
