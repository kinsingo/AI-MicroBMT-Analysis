# DeepX M1 · Object Detection

RK3588, Ubuntu 24.04. Use DX-COM 2.2.0 on a supported compilation host and DX-RT 3.2.0 on the RK3588 host. The compiler produces DXNN. These are the reported experimental versions. [Vendor documentation](https://github.com/DEEPX-AI/dx-compiler)

## Download the inputs

Install the AI-BMT GUI application, matching C++ SDK and user manual for the target OS and architecture. In **Data Download**, choose **Object Detection**, download the original ONNX models and dataset, and locate the accompanying `Calibration_Images`. Keep the evaluation split separate. Set `GUIDE` to the absolute path of this guide's directory and `AI_BMT_SDK` to an extracted working copy of the SDK. Compile in a separate work directory. Set `ONNX` and `CAL` to the chosen source model and calibration directory where the commands use them. [Application](https://www.ai-bmt.com/) · [User manual](https://github.com/kinsingo/SNU_BMT_DOCX)

![AI-BMT Data Download tab](../../../docs/assets/download_model_dataset.png)

[Download instructions](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#L55-L70) · [Original screenshot](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/download_model_dataset.png)

## Convert the models

Place or link the downloaded calibration directory at `Calibration_Images_ObjectDetection/` under a new work directory. Inspect the ONNX input name and the input specification in [the DX-COM configuration](compiler/objectdetection.json). The recipe uses 1,024 images and exponential-moving-average calibration. Match the model input name before compilation. Record any change to the JSON beside the produced DXNN.

~~~sh
dxcom -m "$ONNX" -c "$GUIDE/compiler/objectdetection.json" -o "$PWD/dx-output"
~~~

The binary distribution of this compiler can also expose the executable as `dx_com`. Use the name supplied by the installed 2.2.0 distribution.

## Build the adapter

The [release entry point](runtime/main.cpp) selects the asynchronous adapter. Each input has a separate output buffer and request ID. The host submits a group of requests before waiting by ID. The inspected detection code caps this group at 60. The active output copy expects a single FP32 tensor with 84 × 8,400 elements (the YOLOv5u-S example). Check the compiled DXNN tensor element type, size and layout before running it. The source comments record other contracts, including 25,200 × 85 for YOLOv7, 8,400 × 85 for YOLOv6, and 300 × 6 for YOLOv10. To run a model with one of those layouts, select its verified element count in the output copy and rebuild its own target. A different head arrangement also needs matching decoder logic in the evaluator. A single-core archive is available in `runtime/archived/`. The current board project entry point selected a CPU comparison.

~~~sh
cmake -S "$GUIDE/runtime" -B "$PWD/hal-build" -DAI_BMT_SDK="$AI_BMT_SDK"
cmake --build "$PWD/hal-build" --target AI_BMT_GUI_Submitter
~~~

Run the resulting native target with the matching GUI libraries, plugins, datasets and model tree as described in the [measurement procedure](../../README.md#run-and-compare). Install the executable under a separate working copy of the SDK’s `build/` directory for versions of the GUI that resolve resources relative to the executable.

## Measure and compare

Begin with YOLOv5u-S (CSV model yolov5su) at 640 × 640. Run Single-Stream first, then fixed-N at 2, 3, 4 and 8, then Offline. Save the model digest, selected adapter and submission settings with each result. Expand to the 20-model detection suite, and compare mAP50, latency in ms and throughput in samples/s with the [base measurements](../../../data/detection/base/) and [fixed-N results](../../../data/detection/fixed_n/multi_stream.csv). The shared procedure gives the evaluation and timing sample counts and both CPU reference paths.

The older published multi-request example uses a different upper limit. The historical fixed-N rows have no matching binary hash, device scheduler trace or exact DXNN digest. These materials were checked at source level. A new on-device compilation and performance run was not performed for this revision.
