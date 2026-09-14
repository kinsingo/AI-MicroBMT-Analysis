# Public analysis data

This directory contains the compact, de-identified benchmark exports used to reproduce the data-driven figures, tables, component scores, and profile-conditioned UDS results in the JPDC manuscript. It does not contain model artifacts, datasets, raw platform/database exports, vendor SDK code, or device runtime code.

## Layout

```text
data/
├── classification/
│   ├── base/          # 10 model-family groups × Single-Stream/Offline
│   └── resolution/    # Single-Stream, Offline, and requested fixed-N logs
├── detection/
│   ├── base/          # 7 YOLO-family groups × Single-Stream/Offline
│   └── fixed_n/       # requested fixed-N detection measurements
├── metadata/
│   └── hardware.csv   # optional S7/S8 metadata
└── manifest.csv       # source-to-public provenance, schema, row count, SHA-256
```

The activation-function measurements are the `mobilenet_activation_*` and `resnet_activation_*` files under `classification/base/`. They are not duplicated in another activation directory.

## Measurement subsets

- `classification/base/` contains 455 Single-Stream and 455 Offline records across 67 intended classification models and seven deployment targets. Missing target/model rows remain absent and are handled as coverage or deployment failures by the analysis; they are not synthesized as zero-valued measurements.
- `classification/resolution/single_stream.csv` and `offline.csv` each contain 546 records: seven targets, three models, and 26 square input resolutions from 48 through 448 in steps of 16.
- `classification/resolution/multi_stream.csv` contains 252 measured records: seven targets, three models, resolutions 112/224/448, and requested levels `N={2,3,4,8}`. The manuscript's classification S6 uses only the canonical 224 input; the other measurements are retained as logged provenance.
- `detection/base/` contains 117 Single-Stream and 117 Offline records across 20 intended YOLO-family models. Hailo-8 lacks three intended YOLO12 rows; their absence is preserved and contributes to deployment coverage rather than being silently removed.
- `detection/fixed_n/multi_stream.csv` contains 120 measured records: six completed stacks, five models, and requested levels `N={2,3,4,8}` at the manuscript's canonical 640 input. The compact CSV does not store resolution, so 640 is protocol metadata rather than a per-row field. The QCS6490 detection workflow was not evaluated and is reported as NE, not assigned a zero score.

`query_samples` is the number of samples requested in one inference call. It does not, by itself, establish a particular number of host threads, hardware queues, or independently in-flight requests.

The public CSVs retain **2,608 rows**. The submitted paper's **2,440 measurements** use 910 classification base records, 1,092 classification resolution records, 84 classification fixed-N records at 224, 234 detection base records, and 120 detection fixed-N records. The remaining 168 public rows are classification fixed-N measurements at 112 and 448. No measurements are duplicated to reconcile these totals.

For acquisition and raw-export field mapping, see the [JPDC evaluation guide](../docs/EVALUATION_GUIDE.md). Collecting new hardware measurements is separate from reproducing the included frozen inputs.

## Columns and units

- `accuracy`: classification Top-1 accuracy in percent.
- `mAP50` or `mAP_50`: object-detection mAP at IoU 0.50 in percent. The different spelling is preserved from the compact source exports.
- `sample_latency_average`: average Single-Stream latency in milliseconds.
- `samples_per_second`: aggregate throughput in samples per second.
- `input_resolution`: encoded square input side length, for example `inputResolution:224`.
- `query_samples`: requested fixed-N level.
- `accelerator_type` and `benchmark_model`: deployment-target and source-model identifiers used for exact joins.

The detection fixed-N source contains two trailing unnamed columns. Every value in those columns is empty. They are intentionally retained so that the public file remains byte-for-byte identical to the compact source and its recorded SHA-256 remains valid; the analysis validates and ignores only those empty columns.

## Provenance and integrity

The 38 measurement CSVs were copied without parsing, rounding, reserialization, or column cleanup. Only their paths and filenames changed. In `manifest.csv`:

- `source_path` is the original workspace-relative path used during artifact assembly; it is not an absolute filesystem path.
- `public_path` is the path inside this repository.
- `row_count` excludes the header.
- `columns` is a JSON array serialized inside the CSV field.
- `sha256` is computed from the exact public file bytes and matches the source file.

This is **file-level compact-data provenance**. Original per-run source-model and deployed-artifact hashes, compiler/runtime versions, calibration details, and deployment options cannot be recovered from these compact CSVs. `artifacts/audits/run_manifest.json` records the analysis environment and generated output hashes, not the original hardware execution environment. Preserve separate execution manifests when collecting new results.

`metadata/hardware.csv` is not a measurement log. It records the vendor-reported peak-compute and power values used for the optional metadata-based S7 and S8 components, together with units, inclusion decisions, provenance, and interpretation. Power entries are an operating-range upper bound, TDP, or maximum board power—not measured per-task energy. RTX uses an FP32 TFLOPS figure whereas the NPU rows use INT8 TOPS, so S7 is a qualified sensitivity term rather than a precision-uniform hardware-efficiency comparison. Apple M4 ANE's published 38-TOPS figure is retained only as context and is not used by S7 or S8.

## Privacy and release boundary

These public CSVs contain only task/scenario identifiers, task quality, latency or throughput, deployment-target names, model identifiers, and the fields needed by the resolution/fixed-N analyses. The data directory intentionally excludes personal email addresses, submitter fields, timestamps, host filesystem paths, raw 67-column platform exports, and vendor compiler/runtime sources.
