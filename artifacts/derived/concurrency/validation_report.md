# S6 concurrency-score validation report

## Fixed definition

- `Q(1)=1000/Single-Stream latency_ms`; Offline is a separate measured endpoint.
- `E(N)=Q(N)/(N Q(1))`; each intended scored cell contributes `min(1,max(0,E(N)))/(models x 4)`.
- Quality compatibility uses the same stack/model N=1 result: fixed-N quality >= 15% and relative degradation <= 4%.
- Missing, non-finite, non-positive, or quality-incompatible intended measured cells contribute 0. A wholly unevaluated workflow is NE, not 0.
- Classification subset: MobileNetV2, ResNet-50, ResNet-101 at 224x224. The 112x112 and 448x448 results are not used.
- Detection subset: YOLOv5u-S, YOLOv8-N/S/M, YOLO11-S at 640x640. YOLOv8-S is counted once.

## Input and matrix audit

- `data/classification/resolution/single_stream.csv`: 546 data rows; SHA-256 `f6c158269ebddfdd33c435103b399bfdea34feb03be4adfe20d22cd3b1e88c2b`; ignored empty trailing columns=0.
- `data/classification/resolution/multi_stream.csv`: 252 data rows; SHA-256 `73d420a51a9b54ecd36df4785060a994d27471d16de0958539ec6852340c9573`; ignored empty trailing columns=0.
- `data/classification/resolution/offline.csv`: 546 data rows; SHA-256 `ca9b5e4da2c92abb533df367f26bb997a37c1377db2d2f58c71cb9f9d5d7a921`; ignored empty trailing columns=0.
- `data/detection/base/yolov5_single_stream.csv`: 18 data rows; SHA-256 `fd368776ac51a77b9a86b5d6f11479dce8c3f7068c8db3137cd1f3ea0f1e3195`; ignored empty trailing columns=0.
- `data/detection/base/yolov8_single_stream.csv`: 18 data rows; SHA-256 `4dc1d8c7cb9254428865c6bff261a23b0f25493d9500bbf68244d6ffa1528d50`; ignored empty trailing columns=0.
- `data/detection/base/yolo11_single_stream.csv`: 18 data rows; SHA-256 `3f7c79b159fa9d46ead6917854e68f7f3bb174919ba14134e6fe1767b5380a86`; ignored empty trailing columns=0.
- `data/detection/base/yolov5_offline.csv`: 18 data rows; SHA-256 `b040717feb35e1e94c9c7379c64e7a8f6b8a47f23560d780c4b525f07b0a0644`; ignored empty trailing columns=0.
- `data/detection/base/yolov8_offline.csv`: 18 data rows; SHA-256 `74f8caf625e9b98296a97e4e92b3c9fda8c4fe19a2954a83240af43a615cf54a`; ignored empty trailing columns=0.
- `data/detection/base/yolo11_offline.csv`: 18 data rows; SHA-256 `2d375947adf96d5e71178c742766ad8631a574424115d73e51296546ba7b437d`; ignored empty trailing columns=0.
- `data/detection/fixed_n/multi_stream.csv`: 120 data rows; SHA-256 `19d19d4ec57b0b8b598eb0bcf6a47e8366de5c91b998532f736f61feb115e0b4`; ignored empty trailing columns=2.
- Classification intended matrix: 84 = 7 stacks x 3 models x 4 N levels; measured=84.
- Detection intended matrix: 120 = 6 stacks x 5 unique models x 4 N levels; measured=120.
- Zero-scored intended cells: classification=0, detection=0.
- Quality-incompatible cells: classification=0, detection=0.
- Capped super-linear-efficiency cells: classification=1, detection=3.
- Qualcomm QCS6490 detection is NE because the fixed-N workflow was not evaluated; it is absent from the detection average and is not assigned zero.
- Primary contribution sums and an independent direct recomputation agree within 1e-12 for every scored stack.

## Device scores

### Classification

- RTX PRO 6000 Max-Q: S6=0.758196.
- Apple M4 CPU: S6=0.688614.
- DeepX M1: S6=0.621305.
- Mobilint-ARIES: S6=0.601374.
- Hailo-8: S6=0.515622.
- Apple M4 ANE: S6=0.302578.
- Qualcomm QCS6490: S6=0.209667.

### Object Detection

- Mobilint-ARIES: S6=0.724421.
- Apple M4 ANE: S6=0.655813.
- Apple M4 CPU: S6=0.639964.
- RTX PRO 6000 Max-Q: S6=0.626621.
- Hailo-8: S6=0.529947.
- DeepX M1: S6=0.484048.
- Qualcomm QCS6490: NE.

## Manuscript-safe observations

- The leading stack changes with the selected task subset: RTX PRO 6000 Max-Q leads classification (S6=0.758), whereas Mobilint-ARIES leads detection (S6=0.724). This is a profile/subset-dependent deployment-stack result, not a universal hardware rank.
- In classification, Apple M4 CoreML EP has mean growth G(N)=1.000/1.002/1.003/1.004 at N=2/3/4/8, so aggregate throughput is essentially flat while its mean parallel efficiency falls from 0.500 to 0.125.
- Detection Mobilint-ARIES retains the highest mean N=8 efficiency (0.651); its mean G(8) is 5.208, illustrating a different fixed-N response from the classification CoreML endpoint.
- High Offline throughput does not imply high S6 in the controlled classification subset: Mobilint-ARIES has the largest mean Offline throughput (3385.1 samples/s) but S6=0.601, below RTX PRO 6000 Max-Q at S6=0.758.
- Adjacent aggregate-throughput decreases greater than 1% occur in 8 classification transitions and 3 detection transitions. These are measured stack-model associations; the compact exports do not identify a low-level cause.
- Scores from the two task subsets must be labeled with their model set and resolution. They should not be read as the same workload-independent quantity.

## Output audit

- `s6_workload_cells.csv` contains every intended cell, raw joins, quality decision, E(N), cap, weight, and contribution.
- `classification_s6_workload.csv` and `detection_s6_workload.csv` are task-specific views of the same rows.
- `s6_device_summary.csv` contains device S6 and per-N means; `s6_model_contributions.csv` retains model-level decomposition.
- `throughput_transition_audit.csv` reports every adjacent 1->2->3->4->8 transition and flags drops over 1%.
- `classification_fixed_n_224.pdf` is the manuscript-oriented 2x3 view (top: G(N); bottom: raw Q(N) with a disconnected Offline endpoint).
- `s6_mean_efficiency_by_n.pdf` and `s6_device_scores.pdf` are dependency-free vector summary PDFs generated from `s6_device_summary.csv` values.
- No raw input CSV or Overleaf project is written by this script.

## Reproduction environment

- Python: `3.14.2`; platform: `macOS-15.7.4-arm64-arm-64bit-Mach-O`.
- Script: `src/microbmt_analysis/concurrency.py`; SHA-256 `abdc58a00caded022291bce707d22053f2b2b32b5b2b2c511fe21dd1b8dcd4b0`.
