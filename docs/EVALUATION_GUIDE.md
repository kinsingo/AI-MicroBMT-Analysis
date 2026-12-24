# Evaluation protocol

The package contains the measurements and analysis configuration. To collect measurements on hardware, obtain the models, task datasets, AI-BMT application and device-specific SDKs listed in the [device and task guides](../deployment/README.md).

## Measurements

Classification evaluates Top-1 on 10,000 images with 9,960 timed, and detection evaluates mAP50 on 5,000 with 4,920 timed. Residual images complete the quality evaluation. When warm-up is enabled, the common implementation uses up to 500 classification and 200 detection images. The main evaluation uses one record for each device, model and scenario, with a separate record for each fixed-N request size.

Single-Stream reports latency, Offline measures sustained throughput, and fixed-N submits 2, 3, 4 or 8 inputs per request. The C++ timer brackets inferVision. Intermediate copies, synchronization and output transformations completed by the adapter before returning contribute to the measured time. Class-wise IoU NMS and mAP in the shared detector evaluator run after this interval.

## Deployment paths

Apple uses native Core ML with CPU and Neural Engine enabled. W8A8 conversion used coremltools 9.0 and Xcode 26.3, producing .mlmodelc artifacts. The 25W Jetson Orin Nano Super 8GB used TensorRT 10.3.0.30 INT8 Q/DQ engines. Physical batch ceilings are 32 for 64 engines and 8 for ViT Tiny/Small/Base. ARIES, DX-M1 and Hailo-8 form the detection cohort.

The base gate requires 15% absolute quality, at most 4% relative loss and at least CPU-parity speedup. The Appendix uses each local host for both latency and quality. [Configuration](../config/paper.json) · [Measurement manifest](../data/manifest.csv)
