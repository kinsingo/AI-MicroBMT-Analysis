"""Device keys and shared publication styling for the INT8 study."""
from .paper_config import load

PAPER_CONFIG = load()
BASELINE_DEVICE = PAPER_CONFIG["cpu_reference"]
NPU_ACCELERATORS = tuple(PAPER_CONFIG["uds"]["cohort_devices"])
ALL_ACCELERATORS = (BASELINE_DEVICE, *NPU_ACCELERATORS)
CASE_ANALYSIS_NPUS = NPU_ACCELERATORS
ACCELERATOR_DISPLAY_NAMES = {device: device for device in ALL_ACCELERATORS}
ACCELERATOR_DISPLAY_NAMES["Apple M4 ANE (INT8)"] = "Apple M4 ANE"
ACCELERATOR_COLORS = {
    "Mobilint-ARIES": "#008066",
    "DeepX M1": "#C87900",
    "Hailo-8": "#9656A1",
    "Qualcomm QCS6490": "#CC4014",
    "NVIDIA Jetson Orin Nano": "#43509B",
    "Apple M4 ANE (INT8)": "#1687B0",
}
ACCELERATOR_MARKERS = dict(zip(ACCELERATOR_COLORS, ("^", "v", "D", "P", "X", "s")))
ACTIVATION_NAMES = ("elu", "gelu", "hardswish", "leakyrelu", "mish", "prelu", "relu", "relu6", "selu", "silu")
MODEL_NAME_STRIP_SUFFIXES = (
    "_bgr2rgb_normalized_quantized_model_compiled",
    "_trained_opset13", "_pretrained_opset13", "_pretrained_opset14",
)
CASE_TAU_ACCURACY_DROP_PCT = PAPER_CONFIG["feasibility_gate"]["tau_accuracy_drop_pct"]
CASE_MIN_ABSOLUTE_ACCURACY = PAPER_CONFIG["feasibility_gate"]["minimum_absolute_quality_pct"]
CASE_TOTAL_MODELS = PAPER_CONFIG["classification"]["intended_base_models"]
