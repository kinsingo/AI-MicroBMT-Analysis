# Mobilint ARIES · Object Detection

Core i5-14600K, Ubuntu 22.04. The paper reports compiler 1.1.2, runtime 1.2.0 and MXQ deployments. Obtain the matching Mobilint compiler on a supported conversion host and install the device driver and qbruntime on the inference machine. These are the reported experimental versions. [Vendor documentation](https://docs.mobilint.com/aries/en/latest/core-mode/)

## Download the inputs

Install the AI-BMT GUI application, matching C++ SDK and user manual for the target OS and architecture. In **Data Download**, choose **Object Detection**, download the original ONNX models and dataset, and locate the accompanying `Calibration_Images`. Keep the evaluation split separate. Set `GUIDE` to the absolute path of this guide's directory and `AI_BMT_SDK` to an extracted working copy of the SDK. Compile in a separate work directory. Set `ONNX` and `CAL` to the chosen source model and calibration directory where the commands use them. [Application](https://www.ai-bmt.com/) · [User manual](https://github.com/kinsingo/SNU_BMT_DOCX)

![AI-BMT Data Download tab](../../../docs/assets/download_model_dataset.png)

[Download instructions](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/README.md#L55-L70) · [Original screenshot](https://github.com/kinsingo/AI-MicroBMT/blob/910d653a3b03fb6ec2ba12108dc371d28c84b7ea/download_model_dataset.png)

## Convert the models

Stage the downloaded ONNX files in `onnx_models/` in a new work directory and make the matching `Calibration_Images/` available there. Run the following in the compiler's Python environment. The first script prepares up to 1,024 images. The second script applies per-channel max-percentile quantization and writes `mxq_models/*.mxq`. The detector consumes RGB values scaled to [0,1]. Classification additionally applies ImageNet channel normalization. The separate `compiler/alternative/` directory preserves another device-side compiler recipe. Its output-directory version and options are evidence of a separate implementation. The specific recipe for each historical MXQ remains unverified.

~~~sh
python "$GUIDE/compiler/make_calib.py"
python "$GUIDE/compiler/compile.py"
~~~

## Build the adapter

The entry point selects the multi-request factory in [the detection adapter](runtime/main_objectdetection.cpp). Eight eligible local cores are enumerated across two clusters. The host starts a thread per image, makes a synchronous request on the shared model, and joins the group before advancing. The group limit is 64. Output postprocessing depends on the model family. For YOLOv10 the host selects up to 300 candidates. The enabled core set and MXQ compilation mode describe separate settings. The project entry point inspected on the board selected a CPU comparison. This release selects the accelerator explicitly.

~~~sh
cmake -S "$GUIDE/runtime" -B "$PWD/hal-build" -DAI_BMT_SDK="$AI_BMT_SDK"
cmake --build "$PWD/hal-build" --target AI_BMT_GUI_Submitter
~~~

Run the resulting native target with the matching GUI libraries, plugins, datasets and model tree as described in the [measurement procedure](../../README.md#run-and-compare). Install the executable under a separate working copy of the SDK’s `build/` directory for versions of the GUI that resolve resources relative to the executable.

## Measure and compare

Begin with YOLOv5u-S (CSV model yolov5su) at 640 × 640. Run Single-Stream first, then fixed-N at 2, 3, 4 and 8, then Offline. Save the model digest, selected adapter and submission settings with each result. Use the 20-model suite for the Single-Stream and Offline campaign. Measure fixed-N on the five declared detectors. Four pass the common gate and contribute to the score. Compare mAP50, latency in ms and throughput in samples/s with the [base measurements](../../../data/detection/base/) and [fixed-N results](../../../data/detection/fixed_n/multi_stream.csv). The shared procedure gives the evaluation and timing sample counts and both CPU reference paths.

The fixed-N CSV has no preserved binary/source hash mapping. Compiled MXQ digests matched to those historical runs are unavailable. These materials were checked at source level. A new on-device compilation and performance run was not performed for this revision.
