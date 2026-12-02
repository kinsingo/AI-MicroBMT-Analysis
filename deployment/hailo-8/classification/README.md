# Hailo-8 · Classification

Cortex-A76 host, Ubuntu 24.04. Use the Hailo Dataflow Compiler 3.31 on its supported compilation host and HailoRT 4.23 with the Hailo-8 driver on the inference board. The compiler produces HEF. These are the reported experimental versions. [Vendor documentation](https://hailo.ai/developer-zone/software-downloads/)

## Download the inputs

Install the AI-BMT GUI application, matching C++ SDK and user manual for the target OS and architecture. In **Data Download**, choose **Classification**, download the original ONNX models and dataset, and locate the accompanying `Calibration_Images`. Keep the evaluation split separate. Set `GUIDE` to the absolute path of this guide's directory and `AI_BMT_SDK` to an extracted working copy of the SDK. Compile in a separate work directory. Set `ONNX` and `CAL` to the chosen source model and calibration directory where the commands use them. [Application](https://www.ai-bmt.com/) · [User manual](https://github.com/kinsingo/SNU_BMT_DOCX)

![AI-BMT Data Download tab](../../../docs/assets/download_model_dataset.png)

[Download instructions](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#L55-L70) · [Original screenshot](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/download_model_dataset.png)

## Convert the models

Under a new work directory, expose the downloaded ONNX models under `classification_output_onnx/output_onnx_torchvision/` and calibration images under `classification_calibration_images/`. The optimizer expects prepared 224 × 224 RGB images. Select the same family subdirectories in the parse and optimize scripts when adding model families. The supplied selection covers the torchvision folder. Inspect parse failures and the graph-specific skip list per model.

~~~sh
python "$GUIDE/compiler/parse_clasification_1.py"
python "$GUIDE/compiler/optimize_classification_2.py"
python "$GUIDE/compiler/compile_classification_3.py"
~~~

Inspect the intermediate parsed and quantized HARs and select the final HEF from `classification_compiled_hefs/`.

## Build the adapter

The default [asynchronous adapter](runtime/main.cpp) queues input preparation, individual-frame submission, and output collection. Its matching helper sets the runtime batch parameter to 32. The dependency is supplied separately. The [single-image adapter](runtime/single-stream.cpp) issues synchronous inference. For that path, pass `-DHAL_ENTRY=single-stream.cpp` when configuring a separate build. The host’s requested N, submission size, and configured runtime batch are distinct.

For the asynchronous build, set `HAILO_HELPER_ROOT` to the licensed, matching example directory containing `utils/async_inference.{hpp,cpp}` and `utils/utils.{hpp,cpp}`. Hailo's header requires prior written permission for reproduction or distribution. Obtain the files from your authorized Hailo delivery. [Helper notice](../../../docs/DEPLOYMENT_REFERENCES.md#redistribution-boundary)

~~~sh
cmake -S "$GUIDE/runtime" -B "$PWD/hal-build" -DAI_BMT_SDK="$AI_BMT_SDK" -DHAILO_HELPER_ROOT="$HAILO_HELPER_ROOT"
cmake --build "$PWD/hal-build" --target AI_BMT_GUI_Submitter
~~~

Run the resulting native target with the matching GUI libraries, plugins, datasets and model tree as described in the [measurement procedure](../../README.md#run-and-compare). Install the executable under a separate working copy of the SDK’s `build/` directory for versions of the GUI that resolve resources relative to the executable.

## Measure and compare

Begin with MobileNetV2 at 224 × 224. Run Single-Stream first, then fixed-N at 2, 3, 4 and 8, then Offline. Save the model digest, selected adapter and submission settings with each result. Use the 67-model suite for the Single-Stream and Offline campaign. The fixed-N suite contains MobileNetV2, ResNet-50 and ResNet-101, all three of which contribute to the common score. Compare Top-1, latency in ms and throughput in samples/s with the [base measurements](../../../data/classification/base/) and [fixed-N results](../../../data/classification/fixed_n/multi_stream.csv). The shared procedure gives the evaluation and timing sample counts and both CPU reference paths.

The helper bundle requires permission from Hailo for redistribution. The campaign binary and fixed-N build choice were not preserved. No HEF checksum links those rows to a particular compile. These materials were checked at source level. A new on-device compilation and performance run was not performed for this revision.
