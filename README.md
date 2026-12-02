# AI-MicroBMT analysis

The 36 compact CSVs cover six classification and three object-detection accelerator stacks. Each device/model/scenario configuration was run once, with each fixed-N request size forming a separate configuration.

Use the [JSA manuscript snapshot](https://github.com/kinsingo/AI-MicroBMT-Analysis/tree/jsa-v4) to reproduce the reported tables and figures. The [earlier JPDC analysis](https://github.com/kinsingo/AI-MicroBMT-Analysis/tree/a2a5a21f3d6b552dac777c0752a45ff5ccc8c0a4) remains available at its original revision.

## Run

Install the Python dependencies and execute from the package root.

```bash
python -m pip install -r requirements-lock.txt
python scripts/reproduce_all.py --clean
python scripts/verify_artifacts.py
python -m pytest
```

On Windows, `py -3.12` can select Python explicitly. The analysis uses only packaged inputs. The author-side `scripts/sync_curated.py` can refresh them from the named evaluation folders. The run manifest records the actual software environment.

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
| figures/ | Activation speedup and quality panels, classification fixed-N scaling, detection throughput radar |
| base_scores/ | Matched measurements, main and local-host gate decisions, Appendix case and coverage counts |
| tables/ | Classification cases, scenario medians, component and profile tables |
| uds/ | Shared and conditional scores, supports, bounds, vendor peak ratios, top-two decompositions and sensitivity grids |
| concurrency/, detection_radar/ | Plot coordinates, cell provenance and missing measurements |
| audits/ | Figure source data, environment, artifact hashes and verification reports |

The common gate references each model's Apple M4 ANE (CPU) Single-Stream quality and latency. The Appendix switches both fields to the local host. S1 counts feasible models over the full suite. S2 and S3 compare latency and matched mean quality on the common feasible models. S4 compares actual Offline throughputs. S5 uses the intersection with the declared fixed-N suite and the same-stack Single-Stream baseline. For S6, divide each stack's mean Offline throughput by its vendor-reported peak TOPS, then divide by the highest such ratio on the same task and common model set. [Inputs](data/README.md) | [Configuration](config/paper.json) | [Evaluation guide](docs/EVALUATION_GUIDE.md)
