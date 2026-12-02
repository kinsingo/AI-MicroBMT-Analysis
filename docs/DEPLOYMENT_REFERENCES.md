# Deployment examples and their provenance

This repository reproduces the JSA analyses from the measurement CSVs. The [device and task guides](../README.md#collect-measurements-on-hardware) identify the inspected adapters and the available build or conversion materials for the measured stacks. Hardware data collection also requires the AI-BMT application and HAL library, source models and datasets, a supported accelerator, and its vendor toolchain. The historical examples below provide additional context for backend integration.

The deployment examples are hosted in [`kinsingo/AI-MicroBMT` at commit `910d653a3b03fb6ec2ba12108dc371d28c84b7ea`](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea). Links are pinned so changes to that repository's `main` branch cannot change the referenced examples.

## Classification examples

All paths below are under the upstream `accelerator_AIBMT_evalution_scripts/` directory; the original directory spelling is retained in the links.

| Stack | Pinned example sources | Dependencies and scope |
|---|---|---|
| DeepX M1 | [Single-core adapter](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/DeepX%20M1/runtime/classification_microBMT_singleCore.cpp), [multithreaded adapter](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/DeepX%20M1/runtime/classification_microBMT_multiCore_wait.cpp), [compiler configuration](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/DeepX%20M1/compiler/classification.json) | DX-COM/DXRT, OpenCV, and AI-BMT HAL. The two C++ files define adapter classes; they are not standalone complete applications. |
| Hailo-8 | [Runtime](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Hailo-8/runtime/main.cpp), [compiler examples](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Hailo-8/compiler) | Hailo Dataflow Compiler, HailoRT, OpenCV, AI-BMT HAL, and separately licensed example helpers. See the redistribution boundary below. |
| Mobilint ARIES | [Runtime](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Mobilint-ARIES/runtime/main.cpp), [compiler examples](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Mobilint-ARIES/compiler) | `qbcompiler`, calibration helpers, `qbruntime`, OpenCV, and AI-BMT HAL. Compiler options and calibration preprocessing are campaign specific. |
| Qualcomm QCS6490 | [Runtime](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Rubic%20Pi%203%20%28Qualcomm%20QCS6490%29/runtime/main.cpp), [PTQ examples](https://github.com/kinsingo/AI-MicroBMT/tree/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Rubic%20Pi%203%20%28Qualcomm%20QCS6490%29/PTQ) | ONNX/ONNX Runtime quantization, a QNN-enabled runtime, QNN backend libraries, OpenCV, and AI-BMT HAL. The campaign uses QCS6490 for classification. |

Running the historical examples also requires the AI-BMT HAL, the platform headers and the corresponding vendor libraries. AI-BMT provides the platform and its user documentation. [AI-BMT](https://www.ai-bmt.com/) | [User documentation](https://github.com/kinsingo/SNU_BMT_DOCX)

## Qualcomm classification PTQ

The [archived conversion script](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Rubic%20Pi%203%20%28Qualcomm%20QCS6490%29/PTQ/onnx_to_int8_onnx.py) calls `onnxruntime.quantization.quantize_static` with `quant_format='QDQ'`, `weight_type=QInt8`, `activation_type=QUInt8` and `per_channel=True`. Its calibration reader sorts image paths by name and takes up to 1,024 by default. It resizes RGB images to the input dimensions, divides pixel values by 255, applies ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225), and supplies NCHW tensors.

Inspection of all 67 ONNX files on the inference board confirmed explicit `QuantizeLinear` and `DequantizeLinear` nodes (QDQ), UINT8 activation zero points and INT8 weights with per-channel scales in each model. The 64 non-ViT models use ONNX opset 13, and the three ViTs use opset 14.

The [model checksum list](../data/metadata/qualcomm_classification_onnx_sha256.csv) gives SHA-256 digests of the 67 deployed INT8 files and their name-matched FP32 counterparts found on the board. Compare a regenerated file's SHA-256 with `deployed_int8_sha256` to test byte-for-byte identity. The FP32 files were paired by filename during this audit. The historical conversion log does not establish their input hashes.

ONNX Runtime 1.23.0 with the QNN execution provider was verified on the inference board. The authors recall using ONNX Runtime 1.23.0 for PTQ as well. The archived conversion environment does not independently confirm that version. The exact ordered calibration image list is unknown, which limits exact regeneration from FP32 inputs. The released CSVs suffice to recompute the paper's scores.

## Relating an example to a campaign

An adapter can expose capabilities beyond those configured for a measurement. The DeepX multithreaded adapter declares an internal concurrency limit of 64. The measured fixed-N queries request 2, 3, 4 or 8 inputs. The historical QCS6490 example permits CPU fallback. Deployment records for a new campaign should capture the selected backend, calibration and model settings, timing boundary and matched Single-Stream reference. [DeepX adapter](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/DeepX%20M1/runtime/classification_microBMT_multiCore_wait.cpp#L22) | [QCS6490 example](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Rubic%20Pi%203%20%28Qualcomm%20QCS6490%29/runtime/main.cpp#L76-L83)

## Redistribution boundary

The upstream [Hailo helper header, lines 1–12](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Hailo-8/runtime/utils/utils.hpp#L1-L12), contains a Hailo copyright notice and restricts reproduction, modification, and distribution without prior written permission. That helper bundle is not copied here. A public upstream location does not establish redistribution permission for every file. The AI-BMT distribution and vendor SDKs must be obtained under their own terms; this repository does not relicense them.

## What the public artifact establishes

The released CSVs, [`data/manifest.csv`](../data/manifest.csv), [`config/paper.json`](../config/paper.json), and generated audits establish the inputs and computations behind the reported results. `data/manifest.csv` records compact-file provenance and hashes. `artifacts/revision/audits/run_manifest.json` records the **analysis run's** software environment and generated files; it is not the original hardware-execution manifest.

The package reproduces the paper's numerical analysis from the measurement CSVs. Independent hardware collection requires campaign-specific binaries, calibration and query inputs, platform components, vendor toolchains and compatible hardware. The pinned examples illustrate the upstream deployment interfaces.
