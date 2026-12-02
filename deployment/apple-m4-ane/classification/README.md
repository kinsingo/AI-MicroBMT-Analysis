# Apple M4 ANE · Classification

Mac mini M4, 24 GB unified memory, macOS 15.7.4, native Core ML, coremltools 9.0 and Xcode 26.3. Use Apple Silicon for conversion and the native application. The compiled artifact is an mlmodelc directory. These are the reported experimental versions. [Vendor documentation](https://developer.apple.com/documentation/coreml)

## Download the inputs

Install the AI-BMT GUI application, matching C++ SDK and user manual for the target OS and architecture. In **Data Download**, choose **Classification**, download the original ONNX models and dataset, and locate the accompanying `Calibration_Images`. Keep the evaluation split separate. Set `GUIDE` to the absolute path of this guide's directory and `AI_BMT_SDK` to an extracted working copy of the SDK. Compile in a separate work directory. Set `ONNX` and `CAL` to the chosen source model and calibration directory where the commands use them. [Application](https://www.ai-bmt.com/) · [User manual](https://github.com/kinsingo/SNU_BMT_DOCX)

![AI-BMT Data Download tab](../../../docs/assets/download_model_dataset.png)

[Download instructions](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#L55-L70) · [Original screenshot](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/download_model_dataset.png)

## Convert the models

Place the downloaded ONNX models in the supplied SDK's `build/Model/Classification/` and use `build/Dataset/Classification/{Calibration_Images,Evaluation_Dataset,Test_Dataset}/`. The converter uses sorted calibration inputs from the task profile. Set `MODEL` to the chosen ONNX filename stem or a matching glob. In a dedicated environment on macOS run the following.

~~~sh
python -m pip install -r "$GUIDE/compiler/requirements-coreml.txt"
python "$GUIDE/compiler/compile_coreml_w8a8.py" --root "$AI_BMT_SDK" --task classification --models "$MODEL"
python "$GUIDE/compiler/validate_coreml.py" --root "$AI_BMT_SDK" --task classification --models "$MODEL"
~~~

The pipeline converts the FP32 graph, calibrates W8A8, compiles the Core ML bundle and writes manifests. The [67-model inventory](compiler/model_manifest.csv) contains source, calibration, package and compiled-model digests recorded by the conversion pipeline. Use the converter’s `bundle_sha256` definition to check a directory digest.

## Build the adapter

The [entry point](runtime/main.cpp) selects classification. The [runner](runtime/coreml_runner.mm) permits CPU and Neural Engine execution, prepares single-sample inputs and submits lists of predictions. Set maxBatchSize in the entry point to 1 for Single-Stream, N for each fixed-N run and 32 for Offline, rebuilding when changing that setting. The Core ML execution plan can assign individual operations to the CPU.

~~~sh
cmake -S "$GUIDE/runtime" -B "$PWD/hal-build" -DAI_BMT_SDK="$AI_BMT_SDK"
cmake --build "$PWD/hal-build" --target AI_BMT_GUI_Submitter
~~~

Run the resulting native target with the matching GUI libraries, plugins, datasets and model tree as described in the [measurement procedure](../../README.md#run-and-compare). Install the executable under a separate working copy of the SDK’s `build/` directory for versions of the GUI that resolve resources relative to the executable.

## Measure and compare

Begin with MobileNetV2 at 224 × 224. Run Single-Stream first, then fixed-N at 2, 3, 4 and 8, then Offline. Save the model digest, selected adapter and submission settings with each result. Use the 67-model suite for the Single-Stream and Offline campaign. The fixed-N suite contains MobileNetV2, ResNet-50 and ResNet-101, all three of which contribute to the common score. Compare Top-1, latency in ms and throughput in samples/s with the [base measurements](../../../data/classification/base/) and [fixed-N results](../../../data/classification/fixed_n/multi_stream.csv). The shared procedure gives the evaluation and timing sample counts and both CPU reference paths.

A previously collected raw record matches each of the 12 published fixed-N rows by task, model, requested N and throughput. This matches request metadata, without a per-operation hardware trace or hash of every historical binary. These materials were checked at source level. A new on-device compilation and performance run was not performed for this revision.
