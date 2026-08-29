"""
=============================================================================
  Analysis Configuration  (analysis_config.py)
  ---------------------------------------------------------------------------
  All user-configurable settings for the analysis / visualization scripts.
  Edit ONLY this file when adapting the pipeline to a new benchmark run.
=============================================================================
"""

from pathlib import Path

from .paper_config import load as load_paper_config

PAPER_CONFIG = load_paper_config()

# ============================================================================
# 1. HARDWARE / ACCELERATOR SETTINGS
# ============================================================================

# CPU baseline device name  (used as the reference for speedup & accuracy-drop)
BASELINE_DEVICE = 'Apple M4 CPU'

# Ordered list of ALL accelerators (CPU + NPUs)
ALL_ACCELERATORS = [
    'Apple M4 CPU',
    'Apple M4 ANE',
    'Mobilint-ARIES',
    'DeepX M1',
    'Hailo-8',
    'Qualcomm QCS6490',
    'RTX PRO 6000 Max-Q',
]

# NPU-only accelerators (automatically excludes BASELINE_DEVICE)
NPU_ACCELERATORS = [acc for acc in ALL_ACCELERATORS if acc != BASELINE_DEVICE]

# Colorblind-friendly palette used consistently across publication charts.
ACCELERATOR_COLORS = {
    'Apple M4 CPU':         '#0173B2',   # Blue
    'Apple M4 ANE':         '#56B4E9',   # Light blue
    'Mobilint-ARIES':       '#029E73',   # Green
    'DeepX M1':             '#DE8F05',   # Orange
    'Hailo-8':              '#CC78BC',   # Purple
    'Qualcomm QCS6490':     '#D55E00',   # Vermillion
    'RTX PRO 6000 Max-Q':   '#6F4C9B',   # Dark purple
}

ACCELERATOR_MARKERS = {
    'Apple M4 CPU':         'o',
    'Apple M4 ANE':         's',
    'Mobilint-ARIES':       '^',
    'DeepX M1':             'v',
    'Hailo-8':              'D',
    'Qualcomm QCS6490':     'P',
    'RTX PRO 6000 Max-Q':   'X',
}

# Publication-facing labels.  Keeping the complete map here prevents a chart
# from silently falling back to a historical abbreviation.  Raw CSV keys are
# unchanged, so joins and provenance still match the measurement logs.
ACCELERATOR_DISPLAY_NAMES = {
    'Apple M4 CPU':         'Apple M4 CPU',
    'Apple M4 ANE':         'Apple M4 ANE',
    'Mobilint-ARIES':       'Mobilint-ARIES',
    'DeepX M1':             'DeepX M1',
    'Hailo-8':              'Hailo-8',
    'Qualcomm QCS6490':     'Qualcomm QCS6490',
    'RTX PRO 6000 Max-Q':   'RTX PRO 6000 Max-Q',
}

# ============================================================================
# 2. DATA FOLDER PATHS  (relative to the project root)
# ============================================================================

# Base model variant folders  (single-stream & offline CSVs)
# key → folder name;  CSV filenames are derived as
#   "<folder>/<folder> single-stream results.csv"
#   "<folder>/<folder> offline results.csv"
DATA_FOLDERS = {
    'mobilenet':    'mobilenet variant',
    'resnet':       'resnet variant',
    'convnext':     'convnext variant',
    'resnext50':    'resnext50 variant',
    'vit':          'vit variant',
    'regnet':       'regnet variant',
    'shufflenet':   'shufflenet variant',
    'densenet':     'densenet variant',
}

# Activation variant folders (same CSV naming convention)
ACTIVATION_VARIANT_FOLDERS = {
    'mobilenet_activation':  'mobilenet activation variant',
    'resnet_activation':     'resnet activation variant',
}

# Input resolution variant folder
INPUT_RESOLUTION_FOLDER = 'input resolution variant'

# ============================================================================
# 3. OUTPUT DIRECTORIES
# ============================================================================

BASE_OUTPUT_DIR = Path('analysis_charts')

# Sub-folder names (created automatically by each script)
OUTPUT_SUBDIR_ACTIVATION_SWEEP         = 'activation_sweep'
OUTPUT_SUBDIR_SINGLESTREAM_VS_OFFLINE  = 'singleStream_vs_offline'
OUTPUT_SUBDIR_INPUT_RES_SINGLESTREAM   = 'inputResolution_singleStream'
OUTPUT_SUBDIR_INPUT_RES_OFFLINE        = 'inputResolution_offline'

# ============================================================================
# 4. MODEL NAME NORMALISATION
# ============================================================================

# Suffixes stripped from raw benchmark_model names to create a canonical key.
# Add / remove entries here when on-boarding a new accelerator toolchain.
MODEL_NAME_STRIP_SUFFIXES = [
    '_bgr2rgb_normalized_quantized_model_compiled',
    '_trained_opset13',
    '_pretrained_opset13',
    '_pretrained_opset14',
]

# Width-multiplier tokens that can appear in a model name
WIDTH_MULTIPLIER_MAP = {
    'w0_25': 0.25,
    'w0_5':  0.5,
    'w0_75': 0.75,
    'w1_0':  1.0,
    'w1_5':  1.5,
    'w2_0':  2.0,
}

# ============================================================================
# 5. ACTIVATION SWEEP SETTINGS
# ============================================================================

# Activation functions tested in the sweep
ACTIVATION_NAMES = [
    'elu', 'gelu', 'hardswish', 'leakyrelu', 'mish',
    'prelu', 'relu', 'relu6', 'selu', 'silu',
]

# Recommendation thresholds (accuracy degradation %)
ACTIVATION_REC_CRITICAL_ACC  = 10.0   # absolute accuracy < this → "Not Recommended"
ACTIVATION_REC_HIGH_DEG      = 15.0   # avg degradation % > this → "Problematic"
ACTIVATION_REC_MOD_DEG       =  5.0   # avg degradation % > this → "Acceptable"

# ============================================================================
# 6. INPUT RESOLUTION ANALYSIS SETTINGS
# ============================================================================

# Model families to analyse in the resolution sweep
RESOLUTION_MODEL_FAMILIES = ['MobileNetV2', 'ResNet-50', 'ResNet-101']

# Reference resolution for scaling-factor calculations (pixels)
BASELINE_RESOLUTION = PAPER_CONFIG['classification']['base_resolution']

# Key resolutions printed in summary tables
KEY_RESOLUTIONS = [112, 160, 224, 320, 448]

# ============================================================================
# 7. CASE CLASSIFICATION (generate_cases_analysis.py)
# ============================================================================

# NPUs used for case-classification analysis
CASE_ANALYSIS_NPUS = [
    'DeepX M1',
    'Mobilint-ARIES',
    'Hailo-8',
    'Qualcomm QCS6490',
    'Apple M4 ANE',
    'RTX PRO 6000 Max-Q',
]

# Thresholds
CASE_TAU_ACCURACY_DROP_PCT   = PAPER_CONFIG['feasibility_gate']['tau_accuracy_drop_pct']
CASE_MIN_ABSOLUTE_ACCURACY   = PAPER_CONFIG['feasibility_gate']['minimum_absolute_quality_pct']
CASE_TOTAL_MODELS            = PAPER_CONFIG['classification']['intended_base_models']

# ============================================================================
# 8. MATPLOTLIB / SEABORN DEFAULTS
# ============================================================================

MPL_STYLE          = 'seaborn-v0_8-paper'
MPL_STYLE_FALLBACK = 'seaborn-paper'
SNS_PALETTE        = 'husl'
