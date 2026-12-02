"""Keep decomposed LayerNorm arithmetic in FP32 during FP16 MIL conversion.

Large, finite residual values can overflow when the LayerNorm variance squares
them in FP16. Select this policy before ct.convert; eligible conv/linear/matmul
operations still use FP16 and can subsequently receive W8A8 quantization.
"""
from __future__ import annotations

import numpy as np


def _scalar(var):
    if var is None or var.val is None:
        return None
    value = np.asarray(var.val)
    return value.item() if value.size == 1 else None


def _same_reduction(first, second) -> bool:
    if first.op_type != "reduce_mean" or second.op_type != "reduce_mean":
        return False
    return (first.axes.val is not None and second.axes.val is not None
            and np.array_equal(first.axes.val, second.axes.val)
            and bool(first.keep_dims.val) and bool(second.keep_dims.val))


def _other_input(op, value):
    if op.inputs.get("x") is value:
        return op.inputs.get("y")
    if op.inputs.get("y") is value:
        return op.inputs.get("x")
    return None


def _normalization_operations(block):
    selected = set()
    patterns = 0
    for variance in list(block.operations):
        if variance.op_type == "layer_norm":
            selected.add(variance)
            patterns += 1
            continue
        if variance.op_type != "reduce_mean":
            continue
        square = variance.x.op
        if square is None:
            continue
        if square.op_type == "pow" and _scalar(square.inputs.get("y")) == 2:
            centered = square.inputs["x"]
        elif square.op_type == "square":
            centered = square.inputs["x"]
        elif square.op_type == "mul" and square.inputs.get("x") is square.inputs.get("y"):
            centered = square.inputs["x"]
        else:
            continue
        center = centered.op
        if center is None or center.op_type != "sub":
            continue
        mean = center.inputs["y"].op
        if mean is None or not _same_reduction(mean, variance) or mean.x is not center.inputs["x"]:
            continue
        # Find variance+epsilon -> sqrt -> centered/sqrt. Require the full
        # normalization pattern so ordinary reductions/squares remain FP16.
        for epsilon_add in list(variance.outputs[0].child_ops):
            if epsilon_add.op_type != "add":
                continue
            epsilon = _scalar(_other_input(epsilon_add, variance.outputs[0]))
            if epsilon is None or epsilon <= 0:
                continue
            for denominator in list(epsilon_add.outputs[0].child_ops):
                if denominator.op_type not in ("sqrt", "rsqrt"):
                    continue
                for normalized in list(denominator.outputs[0].child_ops):
                    if denominator.op_type == "sqrt":
                        matches = (normalized.op_type == "real_div"
                                   and normalized.inputs.get("x") is centered
                                   and normalized.inputs.get("y") is denominator.outputs[0])
                    else:
                        matches = (normalized.op_type == "mul"
                                   and _other_input(normalized, denominator.outputs[0]) is centered)
                    if not matches:
                        continue
                    chain = {mean, center, square, variance, epsilon_add, denominator, normalized}
                    # Include learned LayerNorm scale and bias, avoiding casts
                    # between variance/epsilon or between normalization/affine.
                    for scale in list(normalized.outputs[0].child_ops):
                        if scale.op_type != "mul":
                            continue
                        gamma = _other_input(scale, normalized.outputs[0])
                        if gamma is None or gamma.val is None:
                            continue
                        chain.add(scale)
                        for bias in list(scale.outputs[0].child_ops):
                            beta = _other_input(bias, scale.outputs[0]) if bias.op_type == "add" else None
                            if beta is not None and beta.val is not None:
                                chain.add(bias)
                    selected.update(chain)
                    patterns += 1
    return selected, patterns


def compute_precision_for(model_path_or_stem=None):
    """Return (ct FP16ComputePrecision transform, mutable provenance report).

    Selection is structural and independent of model names. The model argument
    is used only for the report. Read the report after ct.convert completes.
    """
    import coremltools as ct
    report = {"policy": "fp32_layernorm_variance_and_affine_v1",
              "model": str(model_path_or_stem) if model_path_or_stem is not None else None,
              "reason": "Prevent finite residual values overflowing when squared for FP16 LayerNorm variance",
              "source_graph_modified": False, "external_io": "float32",
              "conv_linear_matmul_precision": "float16 before W8A8 PTQ",
              "normalization_patterns": 0, "fp32_operations": []}
    seen_blocks = {}

    def selector(op):
        block = op.enclosing_block
        key = id(block)
        if key not in seen_blocks:
            selected, patterns = _normalization_operations(block)
            seen_blocks[key] = selected
            report["normalization_patterns"] += patterns
            report["fp32_operations"].extend({"name": item.name, "operator": item.op_type}
                                            for item in sorted(selected, key=lambda item: item.name))
        return op not in seen_blocks[key]

    return ct.transform.FP16ComputePrecision(op_selector=selector), report
