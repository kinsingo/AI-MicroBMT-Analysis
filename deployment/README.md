# Collect measurements on hardware

These guides cover the six classification stacks and three detection stacks in the paper. Choose the guide matching the model conversion and the C++ HAL used on the target. The performance and quality values already collected for the paper are in the [measurement dataset](../data/README.md).

| Device | Classification | Detection |
|---|---|---|
| Mobilint ARIES | [Classification](aries/classification/README.md) | [Detection](aries/detection/README.md) |
| DeepX M1 | [Classification](deepx-m1/classification/README.md) | [Detection](deepx-m1/detection/README.md) |
| Hailo-8 | [Classification](hailo-8/classification/README.md) | [Detection](hailo-8/detection/README.md) |
| Qualcomm QCS6490 | [Classification](qcs6490/classification/README.md) | — |
| NVIDIA Jetson Orin Nano | [Classification](jetson-orin-nano/classification/README.md) | — |
| Apple M4 ANE | [Classification](apple-m4-ane/classification/README.md) | — |

## Run and compare

1. Use the application’s **Data Download** tab for each evaluated task. Preserve the source ONNX files, the calibration subset and ordered paths, the evaluation images and labels, and SHA-256 digests before conversion. The paper used 1,024 calibration images disjoint from evaluation. The sample list for a new run makes its own subset reproducible.
2. Configure the C++ HAL for the chosen accelerator and scenario. Keep each native executable in its own SDK working copy, beside that application’s resources and libraries. Start the application from the SDK build directory, select the converted model, the downloaded dataset and the full-dataset evaluation. Record the SDK, vendor runtime, compilation and model hashes, driver, power mode, host, input representation, device settings and any fallback.
3. For classification, warm up on 500 images. Use the first 9,960 timed images of the 10,000-image ImageNetV2-TopImages evaluation, with all 10,000 used for Top-1. For detection, warm up on 200 images. Time 4,920 of the 5,000 COCO 2017 validation images and score mAP50 over all 5,000. Apply the same split and task input size across backends. Record data packing, transfer, inference, synchronization and host postprocessing in the timing boundaries of the selected HAL.
4. Record Single-Stream latency in ms and Offline throughput in samples/s across the base suites of 67 classifiers and 20 detectors. Use fixed requests of 2, 3, 4 and 8 images on `mobilenetv2_w1_0`, `resnet50_w1_0`, `resnet101_w1_0` and on `yolov5su`, `yolov8n`, `yolov8s`, `yolov8m`, `yolo11s`. All three classifiers and four detectors contribute to the common S5 score. `yolov8s` fails the ARIES quality gate. Compare each fixed-N throughput with its matched Single-Stream baseline. Record physical tensor batch, async depth and completion policy separately from requested N. A failure to deploy is a missing measurement with a recorded deployment outcome. Include logs for a known failure stage.
5. To run the matched CPU comparisons, use the task’s original FP32 ONNX on the same host with the ONNX Runtime CPU adapter from the GUI SDK, matching input size, images, labels and scenario. Run Single-Stream for the per-host alternative gate, and Single-Stream and Offline on the common Apple M4 CPU for the common gate and CPU-relative performance comparisons respectively. Check precision and execution provider in the log. Use a separate CPU executable and retain the logs for both accelerator and CPU. Match the released CSV by device, model, task, resolution and scenario, and N for fixed requests. A new run measures the current system and can differ in time and quality.

## Source and build provenance

The [source manifest](source_manifest.csv) identifies the inspected source and release contents by SHA-256. `device` indicates a file read from the named device's working tree. `archive` indicates a retained local task example. The two hashes can differ after line-ending normalization, removal of private local notes and paths, relocation of compiler helpers, selection of the evaluated task/input size or adaptation of build paths. `release integration` marks a new target or entry point. Match a measurement through the task guide, which explains the available records and missing historical links. Source inspection and model-hash comparisons do not establish that every historical executable was built from the release source. Vendor SDKs, Hailo example helpers, GUI binaries, model weights and datasets are supplied by their respective distributors. [Redistribution details](../docs/DEPLOYMENT_REFERENCES.md#redistribution-boundary)

The inspected ARIES, Hailo, Jetson and Apple GUI project distributions include the [AI-BMT Committee Apache 2.0 notice](licenses/AI-BMT-Apache-2.0.txt). Its 2025 copyright and licensing text are retained here for files from those projects. Separately licensed SDKs, examples and data retain their own terms. The repository authors’ release notices are in the [root software notice](../LICENSE) and [data notice](../DATA_LICENSE.md).
