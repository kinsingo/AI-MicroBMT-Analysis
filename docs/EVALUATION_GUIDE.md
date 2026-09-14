# Evaluation Guide — Raw Data Collection

The [quick start](../README.md#quick-start) reproduces the JPDC results from the measurements already included in this repository. It does not require an accelerator, an AI-BMT account, model downloads, or new hardware measurements. Use this guide when planning a **new measurement campaign** or tracing how benchmark execution connects to the published analysis.

This guide follows the acquisition and accelerator-integration workflow documented in the earlier [AI-MicroBMT evaluation guide](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#evaluation-guide--raw-data-collection), with the JPDC dataset, scenario, score, and export requirements described below. Historical source references are pinned to upstream commit `910d653a3b03fb6ec2ba12108dc371d28c84b7ea`; they are reference implementations, not a verified reconstruction of every JPDC deployment.

```text
AI-BMT application + models/datasets + vendor SDK/runtime + target hardware
    → model conversion / HAL integration
    → Single-Stream, Offline, and fixed-N measurements
    → private platform exports and deployment records
    → reviewed compact CSVs + provenance manifest
    → campaign-specific analysis and validation
```

## 1. Obtain the execution application

Start at the [AI-BMT platform](https://www.ai-bmt.com/) and its [user-manual repository](https://github.com/kinsingo/SNU_BMT_DOCX). The platform provides installation entry points for Windows x86-64, Linux x86-64, Linux ARM64, and macOS ARM64. Select the C++ application for the target host: the JPDC measurements use the **C++ HAL path**, even though Python interfaces are also available. Follow the selected application's build, library, GUI, and interface instructions; for example, the platform links a [Linux x86-64 submitter guide](https://github.com/kinsingo/AI_BMT_GUI_Submitter_Linux).

The platform homepage, manual repository, and Linux/macOS C++ guide pages were reachable during the public-artifact review on 2026-09-14. This confirms documentation access only. Application installation, authenticated model/data downloads, server export, vendor SDK access, and execution on the seven targets were not tested during that review. Those services and packages are external dependencies; record the application revision and package versions actually used. The analysis repository does not distribute the AI-BMT application or vendor SDKs.

The earlier guide describes uploading completed evaluations to the server and downloading CSV results through the application or web interface. Check the current application's upload and access settings before entering submitter information or running a campaign. Keep the unabridged export and deployment records in private campaign storage; publish the compact fields in Section 5 after review.

## 2. Acquire the declared models and datasets

In the AI-BMT application's **Data Download** tab, obtain the model and dataset bundles for Image Classification and Object Detection. Record the bundle identifier/version and hashes before conversion. The JPDC methodology specifies:

| Task | Evaluation data | Quality metric | Workload |
|---|---|---|---|
| Classification | 10,000 ImageNetV2-TopImages samples | Top-1 accuracy, percent | 67 intended base/activation models; three-model resolution and fixed-N subsets |
| Detection | 5,000 COCO 2017 validation images | mAP at IoU 0.50, percent | 20 intended YOLO-family models; five-model fixed-N subset |

Use the same image membership, labels, source-model identity, query set, and metric for a target and its CPU reference. Preserve the framework's input-hash validation and its separate randomization of canonical query order and backend preprocessing order. Record the actual dataset membership, ordering policy, and any seeds exposed by the application. A different ImageNetV2 selection, a COCO subset, changed labels, or replacement model weights defines a different campaign.

The included CSVs identify models and measured results; they do **not** bundle source ONNX files, trained activation variants, dataset membership files, calibration images, or per-model hashes. Model names alone cannot recover the exact historical binaries or preprocessing. Obtain those items from the execution platform or the authors when exact hardware reruns are required, and retain their identifiers in the new campaign record. Dataset and model access remain subject to their respective distribution terms.

For quantized targets, separately record calibration data membership, preprocessing, sample count, quantization settings, and the resulting artifact hash. Do not infer a shared calibration recipe from one vendor example: the upstream examples contain vendor-specific settings and local directory assumptions.

## 3. Prepare the deployment path and HAL

Install the SDK/compiler and runtime appropriate to the actual device and host. Keep dataset membership, labels, query generation, timing semantics, and task-metric computation in the shared AI-BMT framework. Implement backend model loading, input adaptation, inference, and output adaptation through the HAL. For detection, verify the output adapter's coordinates, class mapping, and postprocessing against the declared metric before collecting the full suite.

The [deployment source review](DEPLOYMENT_REFERENCES.md) records version differences, fallback behavior, missing dependencies, and redistribution limits. The following upstream directories provide concrete integration references. The misspelling in `accelerator_AIBMT_evalution_scripts` is part of the upstream path.

| JPDC target/path | Pinned upstream reference | What is available |
|---|---|---|
| Apple M4 CPU / ANE: ONNX Runtime CPU / CoreML paths | [Apple M4](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Apple%20M4) | C++ runtime example and CMake configuration |
| DeepX M1: compiled `.dxnn` artifact | [DeepX M1](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/DeepX%20M1) | Classification compiler configuration and single-/multi-core C++ examples |
| Hailo-8: compiled `.hef` artifact | [Hailo-8](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Hailo-8) | Classification parse → optimize → compile scripts and C++ runtime |
| Mobilint-ARIES: compiled `.mxq` artifact | [Mobilint-ARIES](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Mobilint-ARIES) | Calibration preparation, compilation, and C++ runtime examples |
| Qualcomm QCS6490: PTQ ONNX through the QNN execution provider | [Rubic Pi 3 (Qualcomm QCS6490)](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Rubic%20Pi%203%20%28Qualcomm%20QCS6490%29) | PTQ/fixed-batch/resolution scripts and C++ runtime |
| RTX PRO 6000 Max-Q: ONNX Runtime CUDA path | [RTX PRO 6000 Max-Q](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/RTX%20PRO%206000%20Max-Q) | Separate Single-Stream and Offline C++ examples |

These examples depend on AI-BMT headers/libraries and vendor packages that are not included here. Some CMake and Python files contain machine-specific paths or selected model-family lists. Adapt and record those settings before building. The directory names `multiCore` or `offline` do not establish that a program implements the JPDC fixed-N protocol; inspect its handling of each inference request. The pinned snapshot primarily provides classification integration examples and does not establish complete detection/fixed-N execution coverage.

The JPDC paper uses vendor-recommended quantized/compiled NPU paths and FP32 source ONNX models for the Apple CPU/ANE and RTX provider paths. Source precision is not proof of the internal arithmetic precision of every provider operation. Record provider options, fallback behavior, compiler/PTQ versions, runtime/driver versions, source and compiled artifact hashes, and conversion/load failures. Results characterize that complete deployment stack.

## 4. Collect the JPDC scenarios

The protocol in manuscript Sections 3.2 and 4.1 is the reference for the following requirements. The released analysis declaration is [config/paper.json](../config/paper.json).

For every `(stack, model, scenario)` measurement, warm up with **500 classification samples** or **250 detection samples**, then evaluate the full declared dataset. The reported per-query latency/throughput excludes one-time conversion, compilation, and model loading; record those stages and failures separately. Record the actual timing scope and any backend synchronization needed to measure completed work.

| Scenario | Request semantics | Compact CSV representation |
|---|---|---|
| Single-Stream | One sample per request; measure average latency | `scenario=Single-Stream`, `sample_latency_average` in milliseconds |
| Offline | Expose the workload for sustained aggregate throughput | `scenario=Offline`, `samples_per_second` |
| Fixed-N | Exactly N samples per inference call, N ∈ {2, 3, 4, 8}; measure aggregate throughput | `scenario=Multi-Stream`, `query_samples=N`, `samples_per_second` |

`Multi-Stream` is the historical CSV scenario label for the fixed-N measurements. `query_samples` specifies samples per call, not a guaranteed count of host threads, independent requests, hardware queues, or active cores. The matched Single-Stream run supplies `Q(1) = 1000 / latency_ms`; Offline is a separate measurement and must not supply a missing fixed-N or Single-Stream result.

| Subset | Models / resolution | Required scenario coverage |
|---|---|---|
| Classification base/activation | 47 architecture variants + 20 activation variants | Matched Single-Stream and Offline over 67 intended models |
| Classification resolution | `mobilenetv2_w1_0`, `resnet50_w1_0`, `resnet101_w1_0`; 48–448 square pixels in steps of 16 | Single-Stream and Offline at all 26 resolutions |
| Classification S6 | Same three models at 224×224 | Matched Single-Stream and N = 2, 3, 4, 8; 84 intended fixed-N cells across seven stacks |
| Detection base | 20 YOLO-family models at 640×640 | Matched Single-Stream and Offline |
| Detection S6 | `yolov5su`, `yolov8n`, `yolov8s`, `yolov8m`, `yolo11s` at 640×640 | Matched Single-Stream and N = 2, 3, 4, 8; 120 fixed-N cells across six evaluated stacks |

The classification fixed-N export also retains measured 112 and 448 resolutions, but JPDC S6 uses only 224. Detection fixed-N CSVs have no resolution field; preserve 640 as explicit campaign metadata instead of claiming it is verified by each row. Qualcomm QCS6490 detection was not evaluated (NE). Detection resolution robustness S3 was also not evaluated. A new campaign that completes either measurement must declare its changed scope.

Retain every intended deployment in a campaign inventory, including compilation failures, runtime failures, quality failures, and missing measurements. Missing result rows do not identify the cause of failure. Keep the failure stage and evidence separately instead of manufacturing a numeric zero. For the published analysis, intended missing or quality-incompatible fixed-N cells contribute zero to S6, while a wholly unevaluated workflow remains NE; these are analysis policies, not replacements for measurement records.

For base-suite feasibility, JPDC uses CPU-parity Single-Stream speedup (`theta=1`), at most **4% relative quality loss**, and at least **15% absolute task quality**. A four-percentage-point drop is not the same as 4% relative loss. Fixed-N quality is compared with the matched **same-stack N=1** result, using the 4% relative-loss and 15% minimum-quality rules. See [concurrency.py](../src/microbmt_analysis/concurrency.py) for its intended-cell denominator and clipping policy.

## 5. Export and prepare compact results

Download the completed results as CSV according to the current application's manual. Retain the original private export unchanged. Inspect its header before converting: the full platform schema is not the same as this repository's compact schema and may change between application revisions.

Use [data/README.md](../data/README.md) and the exact `columns` arrays in [data/manifest.csv](../data/manifest.csv) as the public input contract. The following classification field mappings are present in the pinned [historical converter](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/convert_and_evaluate.py):

| Historical raw export column | Compact column | Meaning |
|---|---|---|
| `accuracy (%)` | `accuracy` | Classification Top-1, percent |
| `sample_latency_average (ms)` | `sample_latency_average` | Mean Single-Stream latency, milliseconds |
| `samples_per_second (FPS)` | `samples_per_second` | Aggregate samples per second |
| `task`, `scenario`, `accelerator_type`, `benchmark_model` | Same column names | Task/scenario and join identities |

For detection, the public base files use `mAP50` and the fixed-N file uses `mAP_50`, both in percent. The old converter does not define detection raw-field mappings; inspect the actual export and map its mAP50 field explicitly. Preserve `query_samples` for every fixed-N row and `input_resolution` for classification resolution/fixed-N rows. The latter uses `inputResolution:224`-style values. The historical detection fixed-N file's two empty trailing columns are retained only for byte-identical paper provenance; their presence does not provide extra measurements.

Select the minimum columns required for each task/scenario before publication. Exclude submitter names, email addresses, credentials, private endpoints, timestamps, raw system logs, and absolute host paths. Inspect the values as well as column names: free-text device/model identifiers can also contain private context. Keep sanitized deployment metadata separately so that removing personal fields does not remove source-model identity, stack versions, conversion settings, and failure evidence.

Treat the model/target mapping as a reviewed join table. Keep distinct precisions, artifacts, runs, and resolution variants distinguishable in private provenance; do not merge them merely because a suffix-stripping rule produces the same name. Reject ambiguous duplicates and unknown task/scenario labels. If several trials represent one intended cell, declare how the representative value was chosen; automatic “keep last” deduplication is not a measurement policy.

### Why the old converter is not a JPDC importer

Do not feed a mixed JPDC export directly into upstream `convert_and_evaluate.py`:

- Its family rules cover classification and skip unrecognized models, including YOLO models.
- Its output schemas omit `query_samples` and detection mAP fields.
- It routes every scenario other than `Single-Stream` to an Offline filename/schema, so fixed-N measurements can be misrouted and lose N.
- Its append mode deduplicates by target, normalized model, scenario, and optional resolution, without N or deployment/run identity.
- It writes the older variant-folder layout and normalizes model strings; it does not produce this release's byte-identical compact files or manifest.

The useful parts are the explicit unit-to-column mappings, family/scenario organization, and normalization review. A new campaign needs an exporter that validates the JPDC task/scenario schemas and records every transformation and excluded row. This release has no general-purpose raw-platform importer.

## 6. Keep a new campaign separate from the frozen paper artifact

The shipped **38 measurement CSVs** are frozen inputs. `data/manifest.csv` records logical source paths, public paths, row counts, ordered columns, and SHA-256 of the exact file bytes. It is file-level provenance. `artifacts/audits/run_manifest.json` records the analysis environment and generated outputs; it is not a hardware-execution manifest and cannot supply missing compiler versions, calibration data, or model hashes.

To reproduce the submitted paper, keep `data/`, `config/paper.json`, and `expected/` unchanged and run the [quick-start commands](../README.md#quick-start). To analyze new measurements:

1. Work in a separate copy or branch with a distinct campaign identifier. Keep its original exports and deployment inventory privately and publish reviewed compact results with logical, non-personal provenance paths.
2. Generate a new manifest from the **final compact bytes**, with exactly the `source_path`, `public_path`, `row_count`, `columns`, and `sha256` fields. Record the exporter revision, normalization mapping, duplicate/trial policy, and each excluded record in campaign provenance. Do not substitute old source paths or old hashes.
3. Declare the baseline, intended model/device set, resolutions, fixed-N levels, quality gate, profile weights, and comparison cohort before computing scores. Update the campaign configuration and all affected loaders/device maps together.
4. Adapt release-specific validation and expected results deliberately. The current [input validator](../src/microbmt_analysis/validation.py), [configuration loader](../src/microbmt_analysis/paper_config.py), and manuscript-golden checks enforce the published cohort and thresholds. Merely replacing CSVs and editing `config/paper.json` does not turn this into an unrestricted campaign runner.
5. Check intended/observed coverage, positive finite timing values, quality units, exact joins, N and resolution membership, failure/NE/N/A distinctions, score denominators, and plotted underlying data before accepting the campaign's own expected-result snapshot. Retain the paper snapshot separately.

Independent hardware runs can differ because of compiler/runtime revisions, model conversion, operating conditions, or measurement variation. Passing a new campaign's checks establishes consistency with that campaign's declared inputs; it does not establish byte-for-byte reproduction of the historical measurements.

## 7. PACT-to-JPDC scoring changes

Reuse the earlier acquisition workflow with the **JPDC** score definitions. The old scoring scripts and old rankings are not replacement inputs for this release.

| Earlier AI-MicroBMT artifact | JPDC analysis artifact |
|---|---|
| S1–S5 plus optional peak-compute S6 and power S7 | S1–S5, measured fixed-N parallel-efficiency **S6**, optional peak-compute **S7**, and power **S8** |
| Base profiles use S1–S5 | Base profiles use S1–S6; fixed-input profiles assign zero weight to resolution S3 |
| Earlier seven-component weight profiles | Declared eight-component Extended profiles: `0.8 × Base + 0.1 × S7 + 0.1 × S8` |
| Earlier classification converter and folder layout | Classification and detection contracts, explicit fixed-N cells, and immutable input manifest |

S7/S8 use the values and inclusion policies in [hardware.csv](../data/metadata/hardware.csv). They are metadata sensitivity terms: vendor peak-compute values use different precision bases, and power entries are reported bounds/TDP/board power, not measured task energy. Missing comparable metadata remains N/A. Preserve the declared common candidate cohort for paired Base/Extended comparisons, and report the component vector alongside any aggregate UDS. S3 and S6 remain conditioned on the selected workload subsets.
