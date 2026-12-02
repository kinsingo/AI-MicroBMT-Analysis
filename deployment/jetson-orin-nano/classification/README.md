# NVIDIA Jetson Orin Nano · Classification

Orin Nano Super 8 GB, Cortex-A78AE, Ubuntu 22.04.5, TensorRT 10.3.0.30 and the 25 W power profile (mode ID 1 on the evaluated setup). Record the output of nvpmodel -q and verify the profile on the target. Build the target-specific plan files on the matching GPU and TensorRT stack. These are the reported experimental versions. [Vendor documentation](https://docs.nvidia.com/deeplearning/tensorrt/)

## Download the inputs

Install the AI-BMT GUI application, matching C++ SDK and user manual for the target OS and architecture. In **Data Download**, choose **Classification**, download the original ONNX models and dataset, and locate the accompanying `Calibration_Images`. Keep the evaluation split separate. Set `GUIDE` to the absolute path of this guide's directory and `AI_BMT_SDK` to an extracted working copy of the SDK. Compile in a separate work directory. Set `ONNX` and `CAL` to the chosen source model and calibration directory where the commands use them. [Application](https://www.ai-bmt.com/) · [User manual](https://github.com/kinsingo/SNU_BMT_DOCX)

![AI-BMT Data Download tab](../../../docs/assets/download_model_dataset.png)

[Download instructions](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#L55-L70) · [Original screenshot](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/download_model_dataset.png)

## Convert the models

On the calibration host, install NumPy, OpenCV, ONNX and ONNX Runtime with its CPU quantization tools. The three commands below were checked through the builder's `--dry-run` mode using ONNX 1.18.0 and ONNX Runtime 1.23.1 with a small calibration fixture. For a profile spanning multiple batch sizes, use an ONNX graph with a dynamic batch dimension. Set `B` to the maximum batch for the chosen model in the [deployed engine inventory](compiler/deployed_int8_engines.csv).

Set `MODEL` to the ONNX filename stem, `ONNX` to that graph, `CAL` to the downloaded Calibration_Images and `ORDER` to a text file listing its relative image paths, one per line. Set `CAL_NAME` to the source name of the supplied calibration split. The script rejects ImageNetV2 evaluation data. Record the selection and preserved order. Provide the upstream crop description in `PREP` and the selection method in `SELECTION`. Calibration uses only the designated split. The converter writes a sample manifest, explicit QDQ ONNX and a matching quantization sidecar. Transfer both the QDQ model and its sidecar to the matching TensorRT build host. The builder verifies the graph hash and evidence of INT8 compute.

~~~sh
python "$GUIDE/compiler/prepare_calibration.py" --images-root "$CAL" --image-list "$ORDER" --output-dir cal-cache --resolution 224 --model-variant "$MODEL" --dataset-name "$CAL_NAME" --dataset-split calibration --preparation-description "$PREP" --selection-description "$SELECTION"
python "$GUIDE/compiler/quantize_int8.py" --onnx "$ONNX" --output "$MODEL.qdq.onnx" --calibration-manifest cal-cache/calibration_manifest.json --model-variant "$MODEL" --resolution 224
python "$GUIDE/compiler/build_int8.py" --onnx "$MODEL.qdq.onnx" --calibration-manifest "$MODEL.qdq.onnx.manifest.json" --engine "$MODEL.int8.plan" --min-batch 1 --opt-batch "$B" --max-batch "$B"
~~~

The QDQ recipe uses symmetric INT8 activations and weights with per-channel weight quantization. Sixty-four models have a maximum batch of 32 and three ViTs have a maximum of 8. The [build audit](compiler/orin_engine_audit.csv) covers 40 INT8 builds. Compare source and engine digests when matching a build to a deployed model. The [conversion inventory](compiler/quantization_inputs.csv) records the ordered calibration-list hashes.

## Build the adapter

The [engine adapter](runtime/tensorrt/selected_engine_classifier.hpp) packs a contiguous tensor batch, sets the engine input shape and uses one stream for input transfer, inference and output transfer before synchronization. The release selects TensorRT INT8. Use the compiled SDK target with CUDA, TensorRT, OpenCV and the matching GUI Qt libraries. The 12 fixed-N records report one stream. Eleven runtime limits were 32 and MobileNetV2 at N=2 recorded 8.

~~~sh
cmake -S "$GUIDE/runtime" -B "$PWD/hal-build" -DAI_BMT_SDK="$AI_BMT_SDK"
cmake --build "$PWD/hal-build" --target AI_BMT_GUI_Submitter
~~~

Run the resulting native target with the matching GUI libraries, plugins, datasets and model tree as described in the [measurement procedure](../../README.md#run-and-compare). Install the executable under a separate working copy of the SDK’s `build/` directory for versions of the GUI that resolve resources relative to the executable.

## Measure and compare

Begin with MobileNetV2 at 224 × 224. Run Single-Stream first, then fixed-N at 2, 3, 4 and 8, then Offline. Save the model digest, selected adapter and submission settings with each result. Use the 67-model suite for the Single-Stream and Offline campaign. The fixed-N suite contains MobileNetV2, ResNet-50 and ResNet-101, all three of which contribute to the common score. Compare Top-1, latency in ms and throughput in samples/s with the [base measurements](../../../data/classification/base/) and [fixed-N results](../../../data/classification/fixed_n/multi_stream.csv). The shared procedure gives the evaluation and timing sample counts and both CPU reference paths.

The 67 engine files in the deployed INT8 directory were hashed on the board and matched to the device model index. A digest identifies the current file. The historical fixed-N logs provide settings but do not identify every measured executable by hash. These materials were checked at source level. A new on-device compilation and performance run was not performed for this revision.
