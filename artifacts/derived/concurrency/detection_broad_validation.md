# Fresh detection broad-suite S1--S6 audit

This table is recomputed from the current raw Single-Stream and Offline CSVs; no prior detection UDS summary is read.

## Fixed gate and formulas

- Intended base suite: 20 unique YOLO models at the fixed 640x640 detection input.
- Gate: both Single-Stream and Offline records present, Offline mAP50 >= 15%, CPU-relative mAP50 degradation <= 4%, and Single-Stream speedup over Apple M4 CPU >= 1.
- Offline mAP50 is the task-quality value, matching the existing UDS implementation; Single-Stream mAP50 is retained as a cross-check.
- SS/Offline mAP50 agreement: maximum absolute difference 0.000099 percentage point across observed rows.
- S1/S2/S4/S5 follow the manuscript Lambda/feasible-set definitions. The observed caps are recomputed over the five evaluated non-CPU workflows.
- S3 is NE because this detection dataset has no resolution sweep. S6 uses the separate five-model fixed-N subset; its subset and resolution are written with the score.
- Missing intended Hailo-8 YOLO12 rows are coverage failures, not removed from the S1 denominator. QCS6490 is a wholly unevaluated detection workflow and remains NE.

## Fresh component values

| Deployment stack | Feasible | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---:|---:|---:|:---:|---:|---:|---:|
| Apple M4 ANE | 20/20 | 1.000000 | 0.562970 | NE | 0.999679 | 0.411172 | 0.655813 |
| Mobilint-ARIES | 17/20 | 0.850000 | 0.603114 | NE | 0.609332 | 0.669645 | 0.724421 |
| DeepX M1 | 19/20 | 0.950000 | 0.378685 | NE | 0.884308 | 0.342985 | 0.484048 |
| Hailo-8 | 14/20 | 0.700000 | 0.394739 | NE | 0.509902 | 0.310574 | 0.529947 |
| RTX PRO 6000 Max-Q | 20/20 | 1.000000 | 0.826333 | NE | 1.000000 | 0.519153 | 0.626621 |
| Qualcomm QCS6490 | NE | NE | NE | NE | NE | NE | NE |

## Gate failures

- Apple M4 ANE: none (20/20 feasible).
- Mobilint-ARIES: yolov5nu [quality_drop_above_tau], yolov5mu [quality_drop_above_tau], yolov8s [quality_drop_above_tau].
- DeepX M1: yolo12n [speedup_below_theta].
- Hailo-8: yolov10n [quality_drop_above_tau], yolov10s [quality_drop_above_tau], yolov10m [quality_below_A_min;quality_drop_above_tau], yolo12n [missing_single_stream;missing_offline;invalid_single_stream_latency;invalid_offline_throughput;invalid_offline_quality], yolo12s [missing_single_stream;missing_offline;invalid_single_stream_latency;invalid_offline_throughput;invalid_offline_quality], yolo12m [missing_single_stream;missing_offline;invalid_single_stream_latency;invalid_offline_throughput;invalid_offline_quality].
- RTX PRO 6000 Max-Q: none (20/20 feasible).

## Input hashes

- `data/detection/base/yolov5_single_stream.csv`: SHA-256 `fd368776ac51a77b9a86b5d6f11479dce8c3f7068c8db3137cd1f3ea0f1e3195`.
- `data/detection/base/yolov5_offline.csv`: SHA-256 `b040717feb35e1e94c9c7379c64e7a8f6b8a47f23560d780c4b525f07b0a0644`.
- `data/detection/base/yolov7_single_stream.csv`: SHA-256 `3238fc289b376311a583d4d1c4d1f599df1e07a027721596d127bb1912be7279`.
- `data/detection/base/yolov7_offline.csv`: SHA-256 `bc320400449c0519dd9cffe205585697afca5a2d1d0bd7ac94b945c8db52bd0a`.
- `data/detection/base/yolov8_single_stream.csv`: SHA-256 `4dc1d8c7cb9254428865c6bff261a23b0f25493d9500bbf68244d6ffa1528d50`.
- `data/detection/base/yolov8_offline.csv`: SHA-256 `74f8caf625e9b98296a97e4e92b3c9fda8c4fe19a2954a83240af43a615cf54a`.
- `data/detection/base/yolov9_single_stream.csv`: SHA-256 `6080d67b970317e9a1c0c49394ff6c24b375e3287ffef2054c3f7cb1f8f942ef`.
- `data/detection/base/yolov9_offline.csv`: SHA-256 `80cb672c5d5e4d3c07d3df3a21586ecd7183fed21e0fa8c2b5590b5b71fbdd5d`.
- `data/detection/base/yolov10_single_stream.csv`: SHA-256 `89e165e301260106c468d9c2ab50946ed4fd143046631e82c677681e31c60ba8`.
- `data/detection/base/yolov10_offline.csv`: SHA-256 `0b2a52f1d21a9ab9d685c265322e1cd88642b36a76d4b9f0d661f07344f6fa43`.
- `data/detection/base/yolo11_single_stream.csv`: SHA-256 `3f7c79b159fa9d46ead6917854e68f7f3bb174919ba14134e6fe1767b5380a86`.
- `data/detection/base/yolo11_offline.csv`: SHA-256 `2d375947adf96d5e71178c742766ad8631a574424115d73e51296546ba7b437d`.
- `data/detection/base/yolo12_single_stream.csv`: SHA-256 `414ac3de362d814326ef35aa754e3b21a1ff7b1e94993c591a36b6e2772e44b1`.
- `data/detection/base/yolo12_offline.csv`: SHA-256 `ee2b14decdc8a68b1c2932c76d507ee6e46a82819ef02fbdf14aa8621a9b52e0`.

## Traceability

- `detection_broad_uds_task_audit.csv` records every device/model gate input, decision, reason, and source line.
- `detection_s1_s6_components.csv` is the manuscript-table source.
- `detection_broad_input_manifest.csv` pins all 14 raw inputs.
