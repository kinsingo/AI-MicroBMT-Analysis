# Compact measurement inputs

The 36 byte-identical compact CSVs contain 1,591 records. The manifest lists relative source and package paths, scenario, row count, ordered columns and SHA-256.

| Task | Single-Stream | Offline | Fixed-N | Total |
|---|---:|---:|---:|---:|
| Classification | 790 | 455 | 72 | 1,317 |
| Detection | 137 | 77 | 60 | 274 |

The primary key consists of task, raw device ID, model, scenario and fixed-N request size where applicable. Classification accuracy is Top-1 percent, and detection mAP50/mAP_50 is percent. Single-Stream latency is in ms, and Offline and fixed-N throughput use samples per second. Task resolutions are 224 and 640. Each fixed-N file contains the four measured N levels (2,3,4,8). Reference rows are joined from the corresponding device and model in the task's base files.

Apple M4 ANE (CPU) supplies Single-Stream quality and latency and actual Offline throughput. All candidates have separate, matched Single-Stream host references for the local comparison. The raw identifier Apple M4 ANE (INT8) is rendered as Apple M4 ANE after cohort selection. [Measurement manifest](manifest.csv) | [Published peak compute](metadata/hardware.csv)
