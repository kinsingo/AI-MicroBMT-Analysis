# Qualcomm QCS6490 · Classification

Cortex-A78/A55, Ubuntu 24.04. The board uses ONNX Runtime 1.23.0 with QNN and the HTP backend. The authors report ONNX Runtime 1.23.0 for the separate PTQ environment. Its exact historical installation has no independent version record. These are the reported experimental versions. [Vendor documentation](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)

## Download the inputs

Install the AI-BMT GUI application, matching C++ SDK and user manual for the target OS and architecture. In **Data Download**, choose **Classification**, download the original ONNX models and dataset, and locate the accompanying `Calibration_Images`. Keep the evaluation split separate. Set `GUIDE` to the absolute path of this guide's directory and `AI_BMT_SDK` to an extracted working copy of the SDK. Compile in a separate work directory. Set `ONNX` and `CAL` to the chosen source model and calibration directory where the commands use them. [Application](https://www.ai-bmt.com/) · [User manual](https://github.com/kinsingo/SNU_BMT_DOCX)

![AI-BMT Data Download tab](../../../docs/assets/download_model_dataset.png)

[Download instructions](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#L55-L70) · [Original screenshot](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/download_model_dataset.png)

## Convert the models

Use a supported conversion host with ONNX, ONNX Runtime quantization, NumPy and Pillow. The script selects up to 1,024 images in filename order from the calibration directory. It accepts JPG, JPEG, PNG and BMP extensions case-insensitively. It resizes RGB inputs, divides the pixel values by 255, applies ImageNet channel normalization and supplies NCHW tensors. It writes explicit QDQ ONNX with UINT8 activations and per-channel INT8 weights.

~~~sh
python "$GUIDE/compiler/onnx_to_int8_onnx.py" --model "$ONNX" --calibration_dir "$CAL" --num_samples 1024 --output_dir "$PWD/qnn-models"
~~~

Compare each generated model with the 67 on-board digests and name-matched FP32 digests in the [model inventory](../../../data/metadata/qualcomm_classification_onnx_sha256.csv). The exact ordered historical image list is unavailable.

## Build the adapter

Install the QNN-enabled ONNX Runtime C++ headers and library and the matching QNN provider and HTP backend libraries. Pass `-DORT_INCLUDE=… -DORT_LIB=…` when these are outside the toolchain search paths. The [adapter](runtime/main_classification.cpp) enables the HTP provider, permits fallback and can issue one image per call with OpenMP workers sharing a session. The release entry point selects HTP, OpenMP and 224. The inspected source also contains other switch settings and a resolution sweep.

~~~sh
cmake -S "$GUIDE/runtime" -B "$PWD/hal-build" -DAI_BMT_SDK="$AI_BMT_SDK"
cmake --build "$PWD/hal-build" --target AI_BMT_GUI_Submitter
~~~

Run the resulting native target with the matching GUI libraries, plugins, datasets and model tree as described in the [measurement procedure](../../README.md#run-and-compare). Install the executable under a separate working copy of the SDK’s `build/` directory for versions of the GUI that resolve resources relative to the executable.

## Measure and compare

Begin with MobileNetV2 at 224 × 224. Run Single-Stream first, then fixed-N at 2, 3, 4 and 8, then Offline. Save the model digest, selected adapter and submission settings with each result. Use the 67-model suite for the Single-Stream and Offline campaign. The fixed-N suite contains MobileNetV2, ResNet-50 and ResNet-101, all three of which contribute to the common score. Compare Top-1, latency in ms and throughput in samples/s with the [base measurements](../../../data/classification/base/) and [fixed-N results](../../../data/classification/fixed_n/multi_stream.csv). The shared procedure gives the evaluation and timing sample counts and both CPU reference paths.

No fixed-N row has a historical binary hash or provider trace. The allowed fallback makes a per-operation assignment to HTP uncertain. These materials were checked at source level. A new on-device compilation and performance run was not performed for this revision.
