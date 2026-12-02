# Hailo-8 · Object Detection

Cortex-A76 host, Ubuntu 24.04. Use the Hailo Dataflow Compiler 3.31 on its supported compilation host and HailoRT 4.23 with the Hailo-8 driver on the inference board. The compiler produces HEF. These are the reported experimental versions. [Vendor documentation](https://hailo.ai/developer-zone/software-downloads/)

## Download the inputs

Install the AI-BMT GUI application, matching C++ SDK and user manual for the target OS and architecture. In **Data Download**, choose **Object Detection**, download the original ONNX models and dataset, and locate the accompanying `Calibration_Images`. Keep the evaluation split separate. Set `GUIDE` to the absolute path of this guide's directory and `AI_BMT_SDK` to an extracted working copy of the SDK. Compile in a separate work directory. Set `ONNX` and `CAL` to the chosen source model and calibration directory where the commands use them. [Application](https://www.ai-bmt.com/) · [User manual](https://github.com/kinsingo/SNU_BMT_DOCX)

![AI-BMT Data Download tab](../../../docs/assets/download_model_dataset.png)

[Download instructions](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#L55-L70) · [Original screenshot](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/download_model_dataset.png)

## Convert the models

Expose the downloaded 640 × 640 RGB calibration JPEGs in `ObjectDetection_Calibration_Images/` and ONNX files in `ObjectDetection_onnxs/` in a new work directory. The optimizer reads sorted lower-case .jpg filenames. Check the parse-stage node selections against the model’s actual YOLO heads. The compiler writes the HEFs under `ObjectDetection_compiled_hars/`.

~~~sh
python "$GUIDE/compiler/parse_1.py"
python "$GUIDE/compiler/objectDetection_optimize_2.py"
python "$GUIDE/compiler/compile_3.py"
~~~

## Build the adapter

The default build selects the [archived multi-YOLO adapter](runtime/archived_multi_yolo/main.cpp), which selects head decoding by family and runs host postprocessing workers (approximately half the host’s reported hardware concurrency). The [device anchor example](runtime/anchor_example/main.cpp) illustrates an anchor-specific host decoder and queued inference. To build this example pass `-DHAL_ENTRY=anchor_example/main.cpp` and supply its matching authorized helpers. Record which decoder, thresholds and NMS configuration ran.

For the asynchronous build, set `HAILO_HELPER_ROOT` to the licensed, matching example directory containing `utils/async_inference.{hpp,cpp}` and `utils/utils.{hpp,cpp}`. Hailo's header requires prior written permission for reproduction or distribution. Obtain the files from your authorized Hailo delivery. [Helper notice](../../../docs/DEPLOYMENT_REFERENCES.md#redistribution-boundary)

~~~sh
cmake -S "$GUIDE/runtime" -B "$PWD/hal-build" -DAI_BMT_SDK="$AI_BMT_SDK" -DHAILO_HELPER_ROOT="$HAILO_HELPER_ROOT"
cmake --build "$PWD/hal-build" --target AI_BMT_GUI_Submitter
~~~

Run the resulting native target with the matching GUI libraries, plugins, datasets and model tree as described in the [measurement procedure](../../README.md#run-and-compare). Install the executable under a separate working copy of the SDK’s `build/` directory for versions of the GUI that resolve resources relative to the executable.

## Measure and compare

Begin with YOLOv5u-S (CSV model yolov5su) at 640 × 640. Run Single-Stream first, then fixed-N at 2, 3, 4 and 8, then Offline. Save the model digest, selected adapter and submission settings with each result. Use the 20-model suite for the Single-Stream and Offline campaign. Measure fixed-N on the five declared detectors. Four pass the common gate and contribute to the score. Compare mAP50, latency in ms and throughput in samples/s with the [base measurements](../../../data/detection/base/) and [fixed-N results](../../../data/detection/fixed_n/multi_stream.csv). The shared procedure gives the evaluation and timing sample counts and both CPU reference paths.

The 20-model campaign has accelerator values for 17 models. YOLO12-N/S/M have deployment failures with no recorded failing stage. A host CPU observation exists for all 20. The example, archived adapter and measured executable lack a digest linking them. The April copy has matching quality but different measured speed for 34 Single-Stream/Offline observations. These materials were checked at source level. A new on-device compilation and performance run was not performed for this revision.
