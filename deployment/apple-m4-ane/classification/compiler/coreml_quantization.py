"""Core ML W8A8 PTQ and conservative graph/device inspection.

The public coremltools A8 API supplies the graph transforms.  Its 9.0 range
collector overwrites extrema before accumulating and recompiles output groups
for each sample.  A scoped replacement below measures the same Core ML graph,
accumulates every sample, and compiles each group once.  Installed packages are
never modified.  This hook is version checked and restored even after failure.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, Iterator

import coremltools as ct
import numpy as np


_CALIBRATION_LOCK = threading.Lock()
_WEIGHTED_TYPES = {"conv", "conv_transpose", "linear", "matmul"}
_TRANSPARENT_TYPES = {"cast", "identity", "reshape", "transpose", "expand_dims", "squeeze"}
_COMPRESSED_TYPES = {"constexpr_affine_dequantize", "constexpr_blockwise_shift_scale"}


def _log(message: str) -> None:
    print(f"[CoreML PTQ] {message}", flush=True)


def _range_update(ranges: dict, name: str, array: np.ndarray) -> None:
    value = np.asarray(array)
    if value.size == 0 or value.dtype.kind not in "fiu":
        return
    lo, hi = float(np.min(value)), float(np.max(value))
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError(f"Non-finite calibration activation: {name}")
    previous = ranges.get(name)
    ranges[name] = {
        "rmin": lo if previous is None else min(lo, previous["rmin"]),
        "rmax": hi if previous is None else max(hi, previous["rmax"]),
    }


def _equalize_concat_ranges(groups: list[list[str]], ranges: dict) -> None:
    """Use one range for each transitively connected concat component."""
    parents: dict[str, str] = {}

    def find(name: str) -> str:
        parents.setdefault(name, name)
        if parents[name] != name:
            parents[name] = find(parents[name])
        return parents[name]

    for group in groups or []:
        if not group:
            continue
        first = find(group[0])
        for name in group[1:]:
            parents[find(name)] = first
    components: dict[str, list[str]] = {}
    for name in parents:
        components.setdefault(find(name), []).append(name)
    for names in components.values():
        available = [ranges[name] for name in names if name in ranges]
        if not available:
            raise ValueError(f"No calibration range for concat component: {names}")
        lo = min(item["rmin"] for item in available)
        hi = max(item["rmax"] for item in available)
        for name in names:
            if name in ranges:
                ranges[name] = {"rmin": lo, "rmax": hi}


def _target_tensor_names(debugger: Any, model_outputs: set[str]) -> set[str]:
    """A superset of names consumed by the installed 9.0 A8 graph patterns."""
    from coremltools.converters.mil.mil.passes.pass_registry import PASS_REGISTRY

    prefix = PASS_REGISTRY["compression::insert_prefix_quantize_dequantize_pair"]
    suffix = PASS_REGISTRY["compression::insert_suffix_quantize_dequantize_pair"]
    core_types = set(prefix.SUPPORTED_OP_TYPES)
    activation_types = set(suffix._allowed_activations)
    required = set()
    for info in debugger.block_info.operations.values():
        op = info.spec
        if op.type in core_types:
            required.update(_refs(op, "x"))
            if op.type in prefix.SUPPORTED_BINARY_OP_TYPES:
                required.update(_refs(op, "y"))
        if op.type in core_types | activation_types:
            required.update(output.name for output in op.outputs if output.name not in model_outputs)
    for names in debugger._get_concat_op_info() or []:
        required.update(names)
    return required


def _prediction_sample(sample: dict, details: dict) -> dict:
    """Core ML requires writable buffers; copy at most the current sample."""
    result = {}
    copied = 0
    for name, value in sample.items():
        array = np.asarray(value)
        if not array.flags.writeable or not array.flags.c_contiguous:
            array = np.array(array, order="C", copy=True)
            copied += array.nbytes
        result[name] = array
    if copied:
        details["calibration_transient_sample_copy_count"] += 1
        details["calibration_transient_sample_peak_bytes"] = max(
            details["calibration_transient_sample_peak_bytes"], copied)
    return result


def _append_range_outputs(spec, block, group, operations, feature_types, reduce_outputs):
    """Expose exact device-side extrema instead of transferring feature maps."""
    used_names = {output.name for op in block.operations for output in op.outputs}
    captures = {}

    def unique(stem):
        name, index = stem, 0
        while name in used_names:
            index += 1
            name = f"{stem}_{index}"
        used_names.add(name)
        return name

    def literal_ints(binding, values):
        value = binding.value
        value.type.tensorType.dataType = ct.proto.MIL_pb2.DataType.INT32
        value.type.tensorType.rank = 1
        value.type.tensorType.dimensions.add().constant.size = len(values)
        value.immediateValue.tensor.ints.values.extend(values)

    def operation(kind, output_name, dtype, rank):
        op = block.operations.add()
        op.type = kind
        name = op.attributes["name"]
        name.type.tensorType.dataType = ct.proto.MIL_pb2.DataType.STRING
        name.immediateValue.tensor.strings.values.append(output_name)
        output = op.outputs.add()
        output.name = output_name
        output.type.tensorType.dataType = dtype
        output.type.tensorType.rank = rank
        for _ in range(rank):
            output.type.tensorType.dimensions.add().constant.size = 1
        return op

    def feature(name, kind, shape=None):
        block.outputs.append(name)
        output = spec.description.output.add()
        output.name = name
        output.type.multiArrayType.dataType = kind
        if shape is not None:
            output.type.multiArrayType.shape.extend(shape)

    supported = {ct.proto.MIL_pb2.DataType.FLOAT16, ct.proto.MIL_pb2.DataType.FLOAT32,
                 ct.proto.MIL_pb2.DataType.INT32}
    for index, source in enumerate(group):
        original = operations[source].outputs[source]
        tensor = original.type.tensorType
        if not reduce_outputs or tensor.dataType not in supported:
            feature(source, feature_types[source])
            captures[source] = {"kind": "tensor", "output": source}
            continue
        rank = tensor.rank
        input_name = source
        if rank == 0:
            # Reduction operators require rank >= 1.  Expanding a scalar is
            # exact and keeps the exported MLMultiArray rank at least one.
            input_name = unique(f"coreml_ptq_range_{index}_expanded")
            expanded = operation("expand_dims", input_name, tensor.dataType, 1)
            expanded.inputs["x"].arguments.add().name = source
            literal_ints(expanded.inputs["axes"].arguments.add(), [0])
            rank = 1
        result = {"kind": "minmax"}
        for label, kind in (("minimum", "reduce_min"), ("maximum", "reduce_max")):
            output_name = unique(f"coreml_ptq_range_{index}_{label}")
            reduction = operation(kind, output_name, tensor.dataType, rank)
            reduction.inputs["x"].arguments.add().name = input_name
            literal_ints(reduction.inputs["axes"].arguments.add(), list(range(rank)))
            keep_dims = reduction.inputs["keep_dims"].arguments.add().value
            keep_dims.type.tensorType.dataType = ct.proto.MIL_pb2.DataType.BOOL
            keep_dims.immediateValue.tensor.bools.values.append(True)
            feature(output_name, feature_types[source], [1] * rank)
            result[label] = output_name
        captures[source] = result
    return captures


@contextmanager
def _group_predictor(spec: Any, weights_dir: str | None) -> Iterator[Any]:
    """Compile one output group and clean only packages created in this scope."""
    holder = predictor = None
    package_path = None
    try:
        holder = ct.models.MLModel(
            spec, weights_dir=weights_dir, skip_model_load=True,
            compute_units=ct.ComputeUnit.CPU_ONLY,
        )
        # A model created from a protobuf owns a new temporary package.
        if not holder.is_temp_package or not holder.package_path:
            raise RuntimeError("Core ML did not create an owned calibration package")
        package_path = Path(holder.package_path)
        with tempfile.TemporaryDirectory(prefix="coreml-calibration-group-") as directory:
            compiled_path = ct.models.utils.compile_model(
                str(package_path), str(Path(directory) / "group.mlmodelc")
            )
            predictor = ct.models.CompiledMLModel(
                compiled_path, compute_units=ct.ComputeUnit.CPU_ONLY
            )
            try:
                yield predictor
            finally:
                predictor = None
                gc.collect()
    finally:
        holder = None
        predictor = None
        gc.collect()
        if package_path is not None:
            shutil.rmtree(package_path, ignore_errors=True)


def _collect_activation_statistics(
    model: Any, sample_data: list[dict], group_size: int, details: dict,
    *, target_only: bool = True, prune_outputs: bool = True, reduce_outputs: bool = True,
) -> dict[str, dict[str, float]]:
    from coremltools.optimize.coreml.experimental._model_debugger import ModelDebugger

    debugger = ModelDebugger(model)
    spec = model.get_spec()
    outputs = {item.name for item in spec.description.output}
    observable = set(debugger.get_intermediate_output_names()) - outputs
    required = _target_tensor_names(debugger, outputs) if target_only else observable
    # The dict follows graph order.  Consecutive groups have nearby graph
    # depths, which also reduces work after unused model tails are pruned.
    names = [name for name in debugger.block_info.operations if name in observable & required]
    # Core ML features support these types; shape/bool/other tensors are not
    # quantization targets and cannot necessarily be appended as output features.
    feature_types = {}
    for name in names:
        kind = ModelDebugger.get_output_feature_type(name, debugger.block_info.operations)
        if kind is not None:
            feature_types[name] = kind
    names = [name for name in names if name in feature_types]
    if not names:
        raise ValueError("No observable intermediate outputs for activation calibration")
    groups = [names[start:start + group_size] for start in range(0, len(names), group_size)]
    ranges: dict[str, dict[str, float]] = {}
    for sample in sample_data:
        for name, value in sample.items():
            _range_update(ranges, name, value)
    details["calibration_input_ranges"] = {
        name: dict(ranges[name]) for name in sample_data[0] if name in ranges
    }
    details["calibration_intermediate_tensor_count"] = len(names)
    details["calibration_observable_intermediate_tensor_count"] = len(observable)
    details["calibration_target_policy"] = "A8 pattern and concat inputs/outputs" if target_only else "all observable intermediates"
    details["calibration_group_outputs_pruned"] = prune_outputs
    details["calibration_model_compile_count"] = 0
    details["calibration_prediction_count"] = 0
    details["calibration_transient_sample_copy_count"] = 0
    details["calibration_transient_sample_peak_bytes"] = 0
    details["stats_capture"] = "coreml_reduce_minmax" if reduce_outputs else "full_intermediate_tensors"
    details["calibration_tiny_output_count"] = 0
    details["calibration_range_outputs"] = {}
    details["calibration_full_tensor_fallbacks"] = []
    for group_number, group in enumerate(groups, 1):
        _log(f"calibration group {group_number}/{len(groups)}: {len(group)} tensors, "
             f"{len(sample_data)} samples, CPU_ONLY")
        cloned_spec = type(spec)()
        cloned_spec.CopyFrom(spec)
        block = ModelDebugger.get_any_block(ModelDebugger.get_model_info(
            _SpecOnlyModel(cloned_spec)
        )).spec
        if prune_outputs:
            del block.outputs[:]
            del cloned_spec.description.output[:]
            cloned_spec.description.predictedFeatureName = ""
            cloned_spec.description.predictedProbabilitiesName = ""
        captures = _append_range_outputs(cloned_spec, block, group, debugger.block_info.operations,
                                         feature_types, reduce_outputs)
        for source, capture in captures.items():
            details["calibration_range_outputs"][source] = {"group": group_number, **capture}
            if capture["kind"] == "minmax":
                details["calibration_tiny_output_count"] += 2
            elif reduce_outputs:
                details["calibration_full_tensor_fallbacks"].append(source)
        with _group_predictor(cloned_spec, model.weights_dir) as predictor:
            details["calibration_model_compile_count"] += 1
            for index, sample in enumerate(sample_data, 1):
                result = predictor.predict(_prediction_sample(sample, details))
                details["calibration_prediction_count"] += 1
                for source, capture in captures.items():
                    output_names = [capture["minimum"], capture["maximum"]] if capture["kind"] == "minmax" else [capture["output"]]
                    for name in output_names:
                        if name not in result:
                            raise RuntimeError(f"Calibration output was not returned: {name}")
                        _range_update(ranges, source, result[name])
                if index == len(sample_data) or index % 128 == 0:
                    _log(f"group {group_number}/{len(groups)} samples {index}/{len(sample_data)}")
        del cloned_spec
    _equalize_concat_ranges(debugger._get_concat_op_info(), ranges)
    details["calibration_ranges"] = ranges
    details["calibration_statistics_sha256"] = hashlib.sha256(
        json.dumps(ranges, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return ranges


class _SpecOnlyModel:
    def __init__(self, spec: Any):
        self.spec = spec

    def get_spec(self) -> Any:
        return self.spec


def _nonfloating_activation_ops(spec: Any) -> list[dict]:
    """Exclude index/shape arithmetic from the floating A8 graph transform."""
    from coremltools.converters.mil.mil.passes.pass_registry import PASS_REGISTRY

    prefix = PASS_REGISTRY["compression::insert_prefix_quantize_dequantize_pair"]
    exclusions = []

    def visit(block, path, inherited):
        dtypes = dict(inherited)
        for op in block.operations:
            dtypes.update({output.name: _dtype(output) for output in op.outputs})
        for index, op in enumerate(block.operations):
            if op.type in prefix.SUPPORTED_OP_TYPES:
                input_types = {}
                for key in (["x", "y"] if op.type in prefix.SUPPORTED_BINARY_OP_TYPES else ["x"]):
                    bindings = op.inputs[key].arguments if key in op.inputs else []
                    input_types[key] = [
                        _dtype(binding.value) if binding.WhichOneof("binding") == "value"
                        else dtypes.get(binding.name) for binding in bindings
                    ]
                if any(not kinds or any(kind not in {"FLOAT16", "FLOAT32"} for kind in kinds)
                       for kinds in input_types.values()):
                    # OptimizationConfig matches the MIL operation's name,
                    # serialized in the name attribute, not its output variable.
                    attribute = op.attributes.get("name")
                    names = list(attribute.immediateValue.tensor.strings.values) if attribute else []
                    if len(names) != 1:
                        raise ValueError(f"Cannot identify nonfloating A8 operation at {path}/{index}")
                    exclusions.append({
                        "name": names[0], "type": op.type, "path": f"{path}/{index}",
                        "input_dtypes": input_types,
                        "reason": "A8 quantize supports floating activations; preserve integer/index/shape arithmetic",
                    })
            for number, child in enumerate(op.blocks):
                visit(child, f"{path}/{index}/block{number}", dtypes)

    for function_name, function in spec.mlProgram.functions.items():
        inherited = {item.name: _dtype(item) for item in function.inputs}
        for block_name, block in function.block_specializations.items():
            visit(block, f"{function_name}/{block_name}", inherited)
    return exclusions


def _weight_quantization_config(model: Any) -> tuple[Any, dict]:
    """Select actual weight operands; preserve normalization/activation constants."""
    from coremltools.converters.mil.frontend.milproto.load import load

    # Use the same deterministic protobuf->PyMIL loader as the public weight
    # API so its op-name overrides refer to the exact constant operations.
    spec = model.get_spec()
    program = ct.models.utils._convert_model_spec_to_pymil_prog(
        model, spec.specificationVersion, load)
    config = ct.optimize.coreml.OptimizationConfig(global_config=None)
    op_config = ct.optimize.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=0)
    selected = {}
    constants = {}

    def constant_ancestors(variable, visited=None):
        visited = set() if visited is None else visited
        producer = variable.op
        if producer is None or id(producer) in visited:
            return []
        visited.add(id(producer))
        if producer.op_type == "const":
            value = np.asarray(variable.val)
            return [producer] if value.dtype.kind == "f" else []
        if producer.op_type in _TRANSPARENT_TYPES and "x" in producer.inputs:
            return constant_ancestors(producer.inputs["x"], visited)
        return []

    def visit(block):
        for op in block.operations:
            if op.op_type == "const":
                value = np.asarray(op.outputs[0].val)
                if value.dtype.kind == "f":
                    constants[op.name] = {"name": op.name, "shape": list(value.shape),
                                          "dtype": str(value.dtype), "elements": int(value.size)}
            if op.op_type in {"conv", "conv_transpose", "linear"}:
                candidates = [("weight", op.inputs["weight"])]
            elif op.op_type == "matmul":
                candidates = [(name, op.inputs[name]) for name in ("x", "y")
                              if constant_ancestors(op.inputs[name])]
            else:
                candidates = []
            for role, variable in candidates:
                for producer in constant_ancestors(variable):
                    value = np.asarray(producer.outputs[0].val)
                    item = selected.setdefault(producer.name, {
                        "name": producer.name, "shape": list(value.shape),
                        "dtype": str(value.dtype), "elements": int(value.size), "uses": [],
                    })
                    item["uses"].append({"operation": op.name, "type": op.op_type, "input": role})
                    config.set_op_name(producer.name, op_config)
            for child in op.blocks:
                visit(child)

    for function in program.functions.values():
        visit(function)
    return config, {
        "weight_quantization_scope": "Only conv/conv_transpose/linear/static-matmul weight operands",
        "selected_weight_constant_count": len(selected),
        "selected_weight_constants": list(selected.values()),
        "preserved_nonweight_float_constant_count": len(constants.keys() - selected.keys()),
        "preserved_nonweight_float_constants": [constants[name] for name in sorted(constants.keys() - selected.keys())],
    }


def _activation_qparams(weight, axes, dtype, quantization_mode, details, tensor_name=None):
    """Compute A8 parameters in FP32, then validate the emitted scale dtype."""
    from coremltools.optimize import _utils as optimize_utils

    source = np.asarray(weight)
    if source.dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError(f"Unsupported activation range dtype: {source.dtype}")
    values = source.astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite A8 calibration bounds: {tensor_name}")
    lower = np.min(values, axis=axes, keepdims=True)
    upper = np.max(values, axis=axes, keepdims=True)
    qlow, qhigh = optimize_utils.get_quant_range_by_dtype(dtype, quantization_mode)
    if quantization_mode == "LINEAR_SYMMETRIC":
        radius = np.maximum(np.abs(lower), np.abs(upper))
        lower, upper = -radius, radius
    elif quantization_mode == "LINEAR":
        lower, upper = np.minimum(lower, np.float32(0)), np.maximum(upper, np.float32(0))
    else:
        raise ValueError(f"Unsupported A8 mode: {quantization_mode}")
    span = upper - lower
    zero_range = span == 0
    ideal_scale = np.where(zero_range, np.float32(1), span / np.float32(qhigh - qlow))
    if not np.isfinite(ideal_scale).all() or np.any(ideal_scale <= 0):
        raise ValueError(f"A8 range cannot produce finite positive FP32 scales: {tensor_name}")
    minimum_scale = np.float32(np.finfo(source.dtype).smallest_subnormal)
    clamp = (ideal_scale < minimum_scale) & ~zero_range
    if np.any(clamp):
        details.setdefault("activation_parameter_scale_clamps", []).append({
            "tensor": tensor_name, "dtype": str(source.dtype),
            "reason": "Positive scale is below the smallest representable value of its emitted dtype",
            "minimum_ideal_scale": float(np.min(ideal_scale)),
            "emitted_minimum_scale": float(minimum_scale), "count": int(np.count_nonzero(clamp)),
        })
    scale = np.maximum(ideal_scale, minimum_scale).astype(source.dtype)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f"A8 scale is not finite/positive after casting to {source.dtype}: {tensor_name}")
    zero_point = None
    if quantization_mode == "LINEAR":
        # The numerator can overflow FP16 even for ordinary [0,1000] ranges.
        denominator = np.where(zero_range, np.float32(1), span)
        zero_point = np.clip(np.rint((np.float32(qlow) * upper - np.float32(qhigh) * lower)
                                     / denominator), qlow, qhigh)
        zero_point = np.where(zero_range, np.float32(0), zero_point).astype(np.float32)
    elif dtype.is_unsigned():
        zero_point = np.full(lower.shape, qhigh // 2, dtype=np.float32)
    if zero_point is not None and not np.isfinite(zero_point).all():
        raise ValueError(f"A8 zero point is not finite: {tensor_name}")
    data = np.rint(values / scale.astype(np.float32))
    if zero_point is not None:
        data = data + zero_point
    data = np.clip(data, qlow, qhigh)
    details["activation_parameter_arithmetic_dtype"] = "float32"
    details["activation_parameter_zero_range_count"] = details.get("activation_parameter_zero_range_count", 0) + int(np.count_nonzero(zero_range))
    details["activation_parameter_scale_clamp_count"] = sum(
        item["count"] for item in details.get("activation_parameter_scale_clamps", []))
    return data, scale.squeeze(), None if zero_point is None else zero_point.squeeze()


def quantize_w8a8(
    model: Any, sample_data: list[dict], *, calibration_op_group_size: int = 16,
    activation_excluded_op_names: list[str] | tuple[str, ...] | None = None,
    activation_mode: str = "linear_symmetric",
) -> tuple[Any, dict]:
    """Calibrate every input sample, apply signed A8 then signed per-channel W8.

    Graph inspection records an INT8 representation, not a guarantee of INT8
    instructions on hardware.  Pass an FP16-compute model with float I/O for
    ANE-compatible float regions.  Memmap-backed sample arrays are accepted.
    """
    if not sample_data:
        raise ValueError("Activation quantization requires calibration samples")
    if calibration_op_group_size <= 0:
        raise ValueError("calibration_op_group_size must be positive")
    if activation_mode not in {"linear_symmetric", "linear"}:
        raise ValueError("activation_mode must be linear_symmetric or linear")
    if model.get_spec().WhichOneof("Type") != "mlProgram":
        raise ValueError("W8A8 quantization requires an ML Program")
    if ct.__version__ != "9.0":
        raise RuntimeError(
            f"Core ML calibration compatibility layer is verified for 9.0, got {ct.__version__}"
        )
    input_names = {item.name for item in model.get_spec().description.input}
    normalized_samples = []
    for index, sample in enumerate(sample_data):
        if set(sample) != input_names:
            raise ValueError(f"Calibration sample {index} inputs differ from {sorted(input_names)}")
        # Normalize buffer objects to ndarray views without materializing the
        # mapping. Readonly buffers are copied transiently at prediction time.
        normalized_samples.append({name: np.asarray(value) for name, value in sample.items()})
    sample_data = normalized_samples
    details = {
        "calibration_sample_count": len(sample_data),
        "calibration_op_group_size": calibration_op_group_size,
        "calibration_engine": "coreml_grouped_cached_minmax",
        "calibration_compute_units": "CPU_ONLY",
        "activation_quantization_mode": activation_mode,
        "compatibility_fixes": [
            "Accumulate minima/maxima across all requested samples",
            "Compile each intermediate-output group once instead of once per sample",
            "Clean up owned intermediate ML packages and compiled bundles after each group",
            "Equalize ranges across transitively connected concat components",
            "Collect exact ranges needed by installed A8 patterns and concat components",
            "Expose only current group outputs so Core ML can prune unused graph tails",
            "Copy readonly inputs transiently for Core ML; writable copy-on-write mappings stay zero-copy",
            "Capture exact reduce_min/reduce_max outputs on Core ML instead of transferring full feature maps",
            "Match A8 range/scale dtype to the original FP16/FP32 tensor dtype",
            "Quantize actual weight operands and preserve nonweight normalization/activation constants",
        ],
        "coremltools_version": ct.__version__,
    }
    started = time.monotonic()
    from coremltools.optimize.coreml import _post_training_quantization as ptq

    activation_config = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode=activation_mode, dtype="int8", granularity="per_tensor", weight_threshold=0,
        )
    )
    exclusions = _nonfloating_activation_ops(model.get_spec())
    dtype_map = {}
    operation_names = set()

    def record_block(block):
        for op in block.operations:
            dtype_map.update({output.name: _dtype(output) for output in op.outputs})
            attribute = op.attributes.get("name")
            names = list(attribute.immediateValue.tensor.strings.values) if attribute else []
            operation_names.update(names)
            for child in op.blocks:
                record_block(child)

    for function in model.get_spec().mlProgram.functions.values():
        dtype_map.update({item.name: _dtype(item) for item in function.inputs})
        for block in function.block_specializations.values():
            record_block(block)
    requested_exclusions = set(activation_excluded_op_names or ())
    unknown = requested_exclusions - operation_names
    if unknown:
        raise ValueError(f"Unknown activation exclusion operation names: {sorted(unknown)}")
    already_excluded = {item["name"] for item in exclusions}
    exclusions.extend({"name": name, "reason": "Preserve sensitive floating computation at caller request"}
                      for name in sorted(requested_exclusions - already_excluded))
    for excluded in exclusions:
        activation_config.set_op_name(excluded["name"], None)
    details["activation_quantization_exclusions"] = exclusions
    details["activation_quantization_exclusion_count"] = len(exclusions)
    if exclusions:
        _log(f"Excluded {len(exclusions)} operations from A8: "
             + ", ".join(item["name"] for item in exclusions[:16]))

    def collect(fpmodel, samples, group_size=-1):
        # The public function passes the requested size positionally in 9.0.
        actual_size = calibration_op_group_size if group_size == -1 else group_size
        return _collect_activation_statistics(fpmodel, samples, actual_size, details)

    def dtype_aware_minmax(activation_stats, var_name):
        kind = dtype_map.get(var_name)
        if kind not in {"FLOAT16", "FLOAT32"}:
            raise ValueError(f"Cannot determine floating A8 range dtype for {var_name}: {kind}")
        bounds = activation_stats[var_name]
        range_context["tensor"] = var_name
        return np.array([bounds["rmin"], bounds["rmax"]],
                        dtype=np.float16 if kind == "FLOAT16" else np.float32)

    range_context = {}

    def stable_activation_parameters(weight, axes, dtype, quantization_mode):
        return _activation_qparams(weight, axes, dtype, quantization_mode, details,
                                   range_context.get("tensor"))

    with _CALIBRATION_LOCK:
        from coremltools.optimize import _utils as optimize_utils
        original = ptq._get_activation_calibration_stats
        original_minmax = optimize_utils.get_min_and_max_values
        original_parameters = optimize_utils.quantize_weight_by_dtype
        ptq._get_activation_calibration_stats = collect
        optimize_utils.get_min_and_max_values = dtype_aware_minmax
        optimize_utils.quantize_weight_by_dtype = stable_activation_parameters
        try:
            _log(f"A8 calibration starts: {len(sample_data)} samples, group size "
                 f"{calibration_op_group_size}")
            activation_model = ct.optimize.coreml.linear_quantize_activations(
                model, activation_config, sample_data,
                calibration_op_group_size=calibration_op_group_size,
            )
        finally:
            ptq._get_activation_calibration_stats = original
            optimize_utils.get_min_and_max_values = original_minmax
            optimize_utils.quantize_weight_by_dtype = original_parameters
    _log("A8 finished; quantizing eligible weights to symmetric per-channel INT8")
    weight_config, selection_report = _weight_quantization_config(activation_model)
    details.update(selection_report)
    _log(f"Selected {selection_report['selected_weight_constant_count']} weight constants; "
         f"preserving {selection_report['preserved_nonweight_float_constant_count']} nonweight float constants")
    quantized = ct.optimize.coreml.linear_quantize_weights(activation_model, weight_config)
    report = inspect_quantization(quantized)
    report.update(details)
    report["elapsed_seconds"] = time.monotonic() - started
    if not report["activation_8bit_quantize_count"]:
        raise RuntimeError("No 8-bit activation quantize operations were generated")
    if not report["compressed_int8_weight_count"]:
        raise RuntimeError("No compressed signed INT8 weights were generated")
    if not report["w8a8_pattern_count"]:
        raise RuntimeError("No weighted operation has both an A8 input and W8 weight path")
    _log(f"W8A8 graph patterns: {report['w8a8_pattern_count']}/"
         f"{report['weighted_op_count']} weighted operations; "
         f"Q={report['quantize_count']}, DQ={report['dequantize_count']}")
    return quantized, report


def _dtype(value: Any) -> str | None:
    try:
        if value.type.WhichOneof("type") != "tensorType":
            return None
        return ct.proto.MIL_pb2.DataType.Name(value.type.tensorType.dataType)
    except (ValueError, AttributeError):
        # NamedValueType and Value share .type, but proto oneof names can vary.
        try:
            return ct.proto.MIL_pb2.DataType.Name(value.type.tensorType.dataType)
        except (ValueError, AttributeError):
            return None


def _refs(op: Any, name: str | None = None) -> list[str]:
    arguments = op.inputs.values() if name is None else ([op.inputs[name]] if name in op.inputs else [])
    return [binding.name for argument in arguments for binding in argument.arguments if binding.name]


def inspect_quantization(model: Any) -> dict:
    """Inspect serialized Q/DQ and compressed-weight paths without decoding blobs."""
    spec = model.get_spec() if hasattr(model, "get_spec") else model
    if spec.WhichOneof("Type") != "mlProgram":
        raise ValueError("Expected a Core ML ML Program")
    counts: Counter = Counter()
    compressed = []
    weighted = []
    quantized_activations = 0
    unsigned_quantized_activations = 0
    pairs = 0

    def block_inspect(block, path, inherited=None):
        nonlocal quantized_activations, unsigned_quantized_activations, pairs
        producers = dict(inherited or {})
        for op in block.operations:
            for output in op.outputs:
                producers[output.name] = (op, output)

        def source(name):
            return producers.get(name, (None, None))

        def input_dtypes(op, key):
            if key not in op.inputs:
                return []
            return [
                _dtype(binding.value if binding.WhichOneof("binding") == "value"
                       else source(binding.name)[1])
                for binding in op.inputs[key].arguments
            ]

        def int8_input(op, key):
            return "INT8" in input_dtypes(op, key)

        def has_constant_input(op, key):
            if key not in op.inputs:
                return False
            return any(binding.WhichOneof("binding") == "value" or
                       constant_path(binding.name) for binding in op.inputs[key].arguments)

        def constant_path(name, seen=None):
            seen = set() if seen is None else seen
            if name in seen:
                return False
            seen.add(name)
            op, _ = source(name)
            if op is None:
                return False
            if op.type == "const" or op.type.startswith("constexpr_"):
                return True
            return op.type in _TRANSPARENT_TYPES and any(
                constant_path(ref, seen) for ref in _refs(op, "x")
            )

        def compressed_path(name, seen=None):
            seen = set() if seen is None else seen
            if name in seen:
                return False
            seen.add(name)
            op, _ = source(name)
            if op is None:
                return False
            if op.type in _COMPRESSED_TYPES:
                data_key = "data" if "data" in op.inputs else "quantized_data"
                return int8_input(op, data_key)
            return op.type in _TRANSPARENT_TYPES and any(
                compressed_path(ref, seen) for ref in _refs(op, "x")
            )

        def activation_dtype(name, seen=None):
            seen = set() if seen is None else seen
            if name in seen:
                return None
            seen.add(name)
            op, _ = source(name)
            if op is None:
                return None
            if op.type == "dequantize":
                return next((kind for kind in input_dtypes(op, "input")
                             if kind in {"INT8", "UINT8"}), None)
            if op.type in _TRANSPARENT_TYPES:
                return next((kind for ref in _refs(op, "x")
                             if (kind := activation_dtype(ref, seen)) is not None), None)
            return None

        for index, op in enumerate(block.operations):
            counts[op.type] += 1
            op_name = op.outputs[0].name if op.outputs else str(index)
            op_path = f"{path}/{index}:{op.type}:{op_name}"
            if op.type == "quantize" and any(_dtype(out) == "INT8" for out in op.outputs):
                quantized_activations += 1
            if op.type == "quantize" and any(_dtype(out) == "UINT8" for out in op.outputs):
                unsigned_quantized_activations += 1
            if op.type == "dequantize":
                pairs += sum(source(ref)[0] is not None and source(ref)[0].type == "quantize"
                             for ref in _refs(op, "input"))
            if op.type in _COMPRESSED_TYPES:
                data_key = "data" if "data" in op.inputs else "quantized_data"
                if int8_input(op, data_key):
                    compressed.append(op_path)
            if op.type in _WEIGHTED_TYPES:
                if op.type == "matmul":
                    weight_keys = [key for key in ("x", "y")
                                   if has_constant_input(op, key)]
                    activation_keys = [key for key in ("x", "y") if key not in weight_keys]
                else:
                    weight_keys, activation_keys = ["weight"], ["x"]
                weight8 = any(compressed_path(ref) for key in weight_keys for ref in _refs(op, key))
                activation_types = {
                    key: sorted({kind for ref in _refs(op, key)
                                 if (kind := activation_dtype(ref)) is not None})
                    for key in activation_keys
                }
                activation8 = [key for key in activation_keys if activation_types[key]]
                signed8 = [key for key in activation_keys if "INT8" in activation_types[key]]
                unsigned8 = [key for key in activation_keys if "UINT8" in activation_types[key]]
                weighted.append({
                    "path": op_path, "type": op.type,
                    "has_static_weight": bool(weight_keys),
                    "int8_activation_inputs": signed8,
                    "uint8_activation_inputs": unsigned8,
                    "activation_8bit_inputs": activation8,
                    "activation_input_quantized_dtypes": activation_types,
                    "activation_inputs": activation_keys,
                    "int8_compressed_weight": weight8,
                    "w8a8_graph_pattern": bool(weight8 and activation8 and
                                                len(activation8) == len(activation_keys)),
                    "w8s8_graph_pattern": bool(weight8 and signed8 and
                                                len(signed8) == len(activation_keys)),
                    "w8u8_graph_pattern": bool(weight8 and unsigned8 and
                                                len(unsigned8) == len(activation_keys)),
                })
            for number, child in enumerate(op.blocks):
                block_inspect(child, f"{op_path}/block{number}", producers)

    for function_name, function in spec.mlProgram.functions.items():
        for block_name, block in function.block_specializations.items():
            block_inspect(block, f"{function_name}/{block_name}")
    return {
        "schema_version": 1, "model_type": "mlProgram",
        "operation_counts": dict(sorted(counts.items())),
        "quantize_count": counts["quantize"], "dequantize_count": counts["dequantize"],
        "activation_int8_quantize_count": quantized_activations,
        "activation_uint8_quantize_count": unsigned_quantized_activations,
        "activation_8bit_quantize_count": quantized_activations + unsigned_quantized_activations,
        "quantize_dequantize_pair_count": pairs,
        "compressed_int8_weight_count": len(compressed),
        "compressed_int8_weight_paths": compressed,
        "weighted_op_count": len(weighted),
        "static_weighted_op_count": sum(item["has_static_weight"] for item in weighted),
        "w8a8_pattern_count": sum(item["w8a8_graph_pattern"] for item in weighted),
        "w8s8_pattern_count": sum(item["w8s8_graph_pattern"] for item in weighted),
        "w8u8_pattern_count": sum(item["w8u8_graph_pattern"] for item in weighted),
        "weighted_operations": weighted,
        "hardware_int8_execution_verified": False,
        "interpretation": "Serialized graph representation; actual INT8 instructions are not inferred.",
    }


def _device_name(device: Any) -> str:
    if device is None:
        return "unknown"
    name = type(device).__name__
    if "NeuralEngine" in name:
        return "ANE"
    if "CPU" in name:
        return "CPU"
    if "GPU" in name:
        return "GPU"
    return name


def compute_plan_report(compiled_path: Path) -> dict:
    """Record Core ML's anticipated placement, not a runtime hardware trace."""
    from coremltools.models.compute_plan import MLComputePlan

    path = Path(compiled_path)
    if not path.is_dir() or path.suffix != ".mlmodelc":
        raise ValueError(f"Expected a compiled .mlmodelc directory: {path}")
    report = {
        "schema_version": 1, "compute_units": "CPU_AND_NE",
        "placement_kind": "Core ML compute plan (anticipated placement)",
        "runtime_hardware_trace_verified": False,
        "status": "unavailable", "operations": [],
    }
    try:
        plan = MLComputePlan.load_from_path(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)

        def visit_structure(structure, prefix):
            if structure.program is not None:
                for name, function in structure.program.functions.items():
                    visit_block(function.block, f"{prefix}/{name}")
            elif structure.pipeline is not None:
                for name, child in structure.pipeline.sub_models:
                    visit_structure(child, f"{prefix}/{name}")
            else:
                raise ValueError("Compute plan has no ML Program structure")

        def visit_block(block, prefix):
            for index, op in enumerate(block.operations):
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                cost = plan.get_estimated_cost_for_mlprogram_operation(op)
                row = {
                    "path": f"{prefix}/{index}:{op.operator_name}",
                    "type": op.operator_name,
                    "outputs": [item.name for item in op.outputs],
                    "preferred_device": _device_name(usage.preferred_compute_device) if usage else "unknown",
                    "supported_devices": sorted({_device_name(item) for item in
                                                 usage.supported_compute_devices}) if usage else [],
                    "estimated_cost_weight": float(cost.weight) if cost else None,
                }
                report["operations"].append(row)
                for number, child in enumerate(op.blocks):
                    visit_block(child, f"{row['path']}/block{number}")

        visit_structure(plan.model_structure, "model")
        preferred = Counter(row["preferred_device"] for row in report["operations"])
        nonconstant = [row for row in report["operations"] if row["type"] != "const"
                       and not row["type"].startswith("constexpr_")]
        report.update({
            "status": "available",
            "operation_count": len(report["operations"]),
            "operation_counts": dict(Counter(row["type"] for row in report["operations"])),
            "preferred_device_counts": dict(preferred),
            "ane_preferred_operation_count": preferred["ANE"],
            "ane_preferred_nonconstant_operation_count": sum(
                row["preferred_device"] == "ANE" for row in nonconstant),
            "cpu_only": bool(nonconstant) and all(row["preferred_device"] == "CPU" for row in nonconstant),
            "unknown_placement_operation_count": preferred["unknown"],
            "estimated_cost_weight_by_preferred_device": {
                name: sum(row["estimated_cost_weight"] or 0.0 for row in report["operations"]
                          if row["preferred_device"] == name) for name in preferred
            },
            "interpretation": "Operation counts and estimated costs are not measured runtime fractions.",
        })
    except Exception as error:
        report.update({"error_type": type(error).__name__, "error": str(error), "cpu_only": None})
    return report
