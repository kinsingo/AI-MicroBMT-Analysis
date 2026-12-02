# Deployment sources and model provenance

The [nine device and task guides](../deployment/README.md) identify the HAL sources, compiler inputs and build settings for each measured stack. The [source manifest](../deployment/source_manifest.csv) records the SHA-256 of each packaged file and, where available, the inspected device or archive copy.

## Interpreting fixed-N measurements

For DeepX, the inspected classification and detection adapters allow up to 30 and 60 outstanding requests, respectively. The measured fixed-N requests contained 2, 3, 4 or 8 images. The Qualcomm classification adapter can use the HTP backend with CPU fallback. A source listing establishes which paths the adapter supports. Identifying which hardware resources were active during a particular run requires runtime evidence. [DeepX classification](../deployment/deepx-m1/classification/README.md) · [DeepX detection](../deployment/deepx-m1/detection/README.md) · [Qualcomm classification](../deployment/qcs6490/classification/README.md)

## Qualcomm classification PTQ

The conversion script uses ONNX Runtime static QDQ quantization with INT8 per-channel weights and UINT8 activations. By default it sorts the calibration image paths by name and uses up to 1,024. It resizes RGB images to the input dimensions, divides pixel values by 255, applies ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225), and supplies NCHW tensors. [Conversion script](../deployment/qcs6490/classification/compiler/onnx_to_int8_onnx.py)

Inspection of all 67 ONNX files on the inference board confirmed explicit QuantizeLinear and DequantizeLinear nodes, UINT8 activation zero points and INT8 weights with per-channel scales in each model. The 64 non-ViT models use ONNX opset 13, and the three ViTs use opset 14.

The checksum list identifies each deployed INT8 file and the FP32 file paired with it by name on the board. Compare a regenerated file's SHA-256 with `deployed_int8_sha256` to test byte-for-byte identity. The conversion log does not establish the input hashes for those runs. [Model checksums](../data/metadata/qualcomm_classification_onnx_sha256.csv)

ONNX Runtime 1.23.0 with the QNN execution provider was verified on the inference board. The authors report the same version for PTQ. The exact PTQ environment and ordered calibration image list could not be independently verified.

## Redistribution boundary

The Hailo example helper carries a copyright notice that requires prior written permission for reproduction, modification and distribution. Obtain the matching helper from an authorized Hailo distribution. The AI-BMT platform and vendor SDKs are distributed under their respective terms. [Hailo helper notice](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/accelerator_AIBMT_evalution_scripts/Hailo-8/runtime/utils/utils.hpp#L1-L12)

## Analysis records

The measurement manifest identifies the exported inputs by source path and checksum. The configuration specifies the comparison cohorts, gates and score weights. The run manifest records the environment used to analyze those inputs. Each hardware guide documents the available evidence linking an adapter or model to a measurement. [Measurement manifest](../data/manifest.csv) · [Configuration](../config/paper.json) · [Analysis run manifest](../artifacts/revision/audits/run_manifest.json)
