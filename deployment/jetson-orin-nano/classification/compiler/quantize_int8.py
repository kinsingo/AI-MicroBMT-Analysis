#!/usr/bin/env python3
"""Static, representative-data INT8 Q/DQ PTQ for TensorRT classifiers.

This creates an ONNX graph, not a TensorRT engine and not an accuracy result.
CPU ONNX Runtime executes the FP32 model to calibrate activation ranges.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


from preprocess import PREPROCESS_ID, preprocess_description, sha256_file
from prepare_calibration import reject_evaluation_dataset


WEIGHTED_OPS = ("Conv", "Gemm", "MatMul")
FORBIDDEN_OPS = {"DynamicQuantizeLinear", "QLinearConv", "QLinearMatMul", "ConvInteger", "MatMulInteger", "QGemm"}


def inside_path(root, relative):
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError("Manifest path escapes its directory: {}".format(relative))
    if Path(relative).is_absolute() or not candidate.is_file():
        raise ValueError("Missing or non-relative manifest file: {}".format(relative))
    return candidate


class CachedCalibrationReader:
    """A CalibrationDataReader-compatible iterator over verified real inputs."""

    def __init__(self, manifest_path, input_name, batch_size=1, allow_partial_batch=False):
        import numpy as np

        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest = self.manifest
        if manifest.get("schema") != "aibmt.calibration-cache.v1":
            raise ValueError("Unsupported calibration manifest schema")
        if manifest.get("dataset", {}).get("split") not in ("train", "calibration"):
            raise ValueError("Only train/calibration data may calibrate this model")
        reject_evaluation_dataset(manifest["dataset"].get("name", ""), manifest["dataset"].get("images_root", ""))
        if manifest.get("preprocessing", {}).get("id") != PREPROCESS_ID:
            raise ValueError("Calibration preprocessing does not match the benchmark")
        self.samples = manifest.get("samples", [])
        if not self.samples or len(self.samples) != manifest.get("image_count"):
            raise ValueError("Calibration sample count mismatch or empty data")
        if batch_size < 1 or (len(self.samples) % batch_size and not allow_partial_batch):
            raise ValueError("Fixed-batch calibration image count must be divisible by batch-size; no padding or dropping samples")
        self.input_name, self.batch_size, self.position = input_name, batch_size, 0
        self.total_images_read = 0
        self.paths = []
        image_hashes = set()
        resolution = int(manifest["resolution"])
        if manifest["preprocessing"] != preprocess_description(resolution):
            raise ValueError("Calibration preprocessing parameters do not match this implementation")
        expected = (1, 3, resolution, resolution)
        for sample in self.samples:
            reject_evaluation_dataset(sample["source_relative_path"])
            source_hash = sample["source_sha256"]
            if source_hash in image_hashes or len(source_hash) != 64:
                raise ValueError("Duplicate or malformed calibration source hash")
            image_hashes.add(source_hash)
            path = inside_path(self.manifest_path.parent, sample["cache_relative_path"])
            if sha256_file(path) != sample["cache_sha256"]:
                raise ValueError("Calibration cache hash mismatch: {}".format(path))
            array = np.load(str(path), allow_pickle=False)
            if array.dtype != np.float32 or array.shape != expected or not np.isfinite(array).all():
                raise ValueError("Invalid calibration tensor: {}".format(path))
            self.paths.append(path)

    def get_next(self):
        import numpy as np

        if self.position == len(self.paths):
            return None
        next_position = min(self.position + self.batch_size, len(self.paths))
        arrays = [np.load(str(path), allow_pickle=False) for path in self.paths[self.position:next_position]]
        self.total_images_read += next_position - self.position
        self.position = next_position
        return {self.input_name: np.ascontiguousarray(np.concatenate(arrays, axis=0), dtype=np.float32)}

    def rewind(self):
        self.position = 0

    def __len__(self):
        return (len(self.paths) + self.batch_size - 1) // self.batch_size


def dimensions(value):
    return [dim.dim_value if dim.HasField("dim_value") else None for dim in value.type.tensor_type.shape.dim]


def model_sources(path, onnx):
    """Hash external weight files as well as the protobuf before loading data."""
    graph = onnx.load(str(path), load_external_data=False)
    locations = set()
    for tensor in graph.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            fields = {entry.key: entry.value for entry in tensor.external_data}
            locations.add(fields["location"])
    files = [{"path": str(path.resolve()), "sha256": sha256_file(path)}]
    for location in sorted(locations):
        external = inside_path(path.parent, location)
        files.append({"path": str(external), "sha256": sha256_file(external)})
    return files


def validate_fp32(model, resolution, batch_size, onnx):
    if model.functions:
        raise ValueError("Local ONNX functions require a separately validated flat export")
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    inputs = [value for value in model.graph.input if value.name not in initializers]
    if len(inputs) != 1 or len(model.graph.output) != 1:
        raise ValueError("This classifier pipeline requires exactly one image input and one output")
    image_input, output = inputs[0], model.graph.output[0]
    if image_input.type.tensor_type.elem_type != onnx.TensorProto.FLOAT or output.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError("External input and output must be FP32")
    shape = dimensions(image_input)
    output_shape = dimensions(output)
    if len(shape) != 4 or shape[1:] != [3, resolution, resolution]:
        raise ValueError("Expected [N,3,{0},{0}] input, got {1}".format(resolution, shape))
    if shape[0] is not None and shape[0] != batch_size:
        raise ValueError("Fixed ONNX batch {} requires --batch-size {}".format(shape[0], shape[0]))
    if len(output_shape) != 2 or output_shape[1] != 1000:
        raise ValueError("Expected classifier output [N,1000], got {}".format(output_shape))
    opset = next((item.version for item in model.opset_import if item.domain in ("", "ai.onnx")), 0)
    if opset < 13:
        raise ValueError("Per-channel Q/DQ needs ONNX opset >=13; re-export and validate the original FP32 model first")
    targets, names = [], set()
    for index, node in enumerate(model.graph.node):
        if node.op_type in FORBIDDEN_OPS or node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            raise ValueError("Input is already quantized or contains an unsupported quantized operator")
        if any(attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for attribute in node.attribute):
            raise ValueError("Control-flow/subgraph models require a separate quantization policy")
        if not node.name:
            node.name = "aibmt_{}_{}".format(node.op_type, index)
        if node.name in names:
            raise ValueError("Duplicate ONNX node name: {}".format(node.name))
        names.add(node.name)
        if node.op_type not in WEIGHTED_OPS:
            continue
        if node.domain not in ("", "ai.onnx") or len(node.input) < 2 or node.input[1] not in initializers:
            raise ValueError("{} requires a constant initializer weight; export/fold constants before PTQ".format(node.name))
        weight = initializers[node.input[1]]
        if weight.data_type != onnx.TensorProto.FLOAT:
            raise ValueError("{} weight is not FP32".format(node.name))
        attributes = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
        if node.op_type == "Gemm" and attributes.get("beta", 1.0) != 1.0:
            # ORT's QDQGemm can reset beta even when QuantizeBias=False.
            raise ValueError("{} has Gemm beta != 1; normalize this in a separately validated FP32 export first".format(node.name))
        axis = 0 if node.op_type == "Conv" or (node.op_type == "Gemm" and attributes.get("transB", 0)) else 1
        if node.op_type in ("Gemm", "MatMul") and len(weight.dims) != 2:
            raise ValueError("{} requires a rank-2 classifier weight for the explicit per-channel policy".format(node.name))
        targets.append({"name": node.name, "op_type": node.op_type, "weight": node.input[1],
                        "weight_axis": axis, "weight_channels": weight.dims[axis]})
    if not targets:
        raise ValueError("No Conv/Gemm/MatMul weights found to quantize")
    return image_input.name, targets


def audit_qdq(model, targets, onnx):
    """Reject asymmetric/unsigned/dynamic/INT32-bias or missing quantization."""
    import numpy as np

    onnx.checker.check_model(model)
    initializers = {tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    producers = {output: node for node in model.graph.node for output in node.output}
    nodes = {node.name: node for node in model.graph.node}
    counts = Counter(node.op_type for node in model.graph.node)
    if any(counts[name] for name in FORBIDDEN_OPS) or not counts["QuantizeLinear"] or not counts["DequantizeLinear"]:
        raise ValueError("Expected static explicit Q/DQ, not QOperator or dynamic quantization")
    for node in model.graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        if node.domain not in ("", "ai.onnx") or len(node.input) != 3:
            raise ValueError("Q/DQ must have standard-domain constant scale and explicit signed zero point")
        scale = initializers.get(node.input[1])
        zero = initializers.get(node.input[2])
        if scale is None or scale.dtype != np.float32 or not np.isfinite(scale).all() or not np.all(scale > 0):
            raise ValueError("Non-constant, non-positive, non-FP32 or non-finite Q/DQ scale")
        if zero is None or zero.dtype != np.int8 or not np.all(zero == 0):
            raise ValueError("TensorRT requires signed INT8 symmetric zero points; INT32 bias DQ is excluded")
        if node.op_type == "QuantizeLinear" and node.input[0] not in initializers and scale.size != 1:
            raise ValueError("Activations must use per-tensor quantization")
    for target in targets:
        node = nodes.get(target["name"])
        if node is None:
            raise ValueError("Quantization unexpectedly removed a target node")
        activation_dq = producers.get(node.input[0])
        weight_dq = producers.get(node.input[1])
        if activation_dq is None or activation_dq.op_type != "DequantizeLinear":
            raise ValueError("Missing activation quantization for {}".format(node.name))
        activation_q = producers.get(activation_dq.input[0])
        if activation_q is None or activation_q.op_type != "QuantizeLinear":
            raise ValueError("Missing static activation Q/DQ pair for {}".format(node.name))
        if weight_dq is None or weight_dq.op_type != "DequantizeLinear":
            raise ValueError("Missing quantized weight for {}".format(node.name))
        weight = initializers.get(weight_dq.input[0])
        scale = initializers[weight_dq.input[1]]
        axis = next((attr.i for attr in weight_dq.attribute if attr.name == "axis"), 1)
        if weight is None or weight.dtype != np.int8 or scale.ndim != 1 or scale.size != target["weight_channels"] or axis != target["weight_axis"]:
            raise ValueError("Wrong per-channel INT8 weight layout for {}".format(node.name))
        if len(node.input) > 2 and node.input[2] in producers and producers[node.input[2]].op_type == "DequantizeLinear":
            raise ValueError("Quantized bias DQ is outside this TensorRT policy")
    return {"operator_counts": dict(sorted(counts.items())), "quantized_weighted_nodes": targets,
            "activation_type": "INT8 symmetric, per-tensor", "weight_type": "INT8 symmetric, per-output-channel",
            "bias_policy": "retain original FP32 bias", "result": "PASS"}


def calibration_smoke(fp32_path, qdq_path, reader, batches, ort):
    """Unlabelled numerical sanity only; never claim classification accuracy."""
    import numpy as np

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sessions = [ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                for path in (fp32_path, qdq_path)]
    reader.rewind()
    total, agreements, max_abs, abs_sum, elements = 0, 0, 0.0, 0.0, 0
    for _ in range(min(batches, len(reader))):
        data = reader.get_next()
        original, quantized = [session.run(None, data)[0] for session in sessions]
        if original.shape != quantized.shape or not np.isfinite(original).all() or not np.isfinite(quantized).all():
            raise ValueError("FP32/QDQ smoke execution returned invalid or mismatched outputs")
        difference = np.abs(original.astype(np.float64) - quantized.astype(np.float64))
        total += original.shape[0]
        agreements += int(np.sum(original.argmax(axis=1) == quantized.argmax(axis=1)))
        max_abs = max(max_abs, float(difference.max()))
        abs_sum += float(difference.sum())
        elements += difference.size
    return {"images": total, "argmax_agreement_fraction": agreements / total,
            "max_abs_output_error": max_abs, "mean_abs_output_error": abs_sum / elements,
            "purpose": "unlabelled calibration sanity only; not held-out accuracy or TensorRT validation"}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--onnx", required=True, type=Path, help="Original FP32 ONNX, not a pre-quantized graph")
    result.add_argument("--output", required=True, type=Path, help="New explicit-QDQ ONNX path")
    result.add_argument("--calibration-manifest", required=True, type=Path)
    result.add_argument("--model-variant", required=True)
    result.add_argument("--resolution", required=True, type=int)
    result.add_argument("--batch-size", type=int, default=1, help="Calibration batch, not inference benchmark batch")
    result.add_argument("--calibration-method", choices=("minmax", "entropy", "percentile"), default="minmax")
    result.add_argument("--percentile", type=float, default=99.99)
    result.add_argument("--smoke-batches", type=int, default=4)
    return result


def quantize(args):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if args.batch_size < 1 or args.resolution < 1 or args.smoke_batches < 1 or not 0 < args.percentile <= 100:
        raise ValueError("Invalid batch, resolution, smoke-batches, or percentile")
    output = args.output.resolve()
    sidecar = Path(str(output) + ".manifest.json")
    if output.exists() or sidecar.exists():
        raise ValueError("Output ONNX/manifest already exists; use a new model-version path")
    source_files = model_sources(args.onnx.resolve(), onnx)
    original = onnx.load(str(args.onnx))
    onnx.checker.check_model(original)
    input_name, targets = validate_fp32(original, args.resolution, args.batch_size, onnx)
    image_input = next(value for value in original.graph.input if value.name == input_name)
    dynamic_batch = dimensions(image_input)[0] is None
    reader = CachedCalibrationReader(args.calibration_manifest, input_name, args.batch_size,
                                     allow_partial_batch=dynamic_batch)
    if reader.manifest["model_variant"] != args.model_variant or reader.manifest["resolution"] != args.resolution:
        raise ValueError("Calibration cache variant/resolution differs from this model")
    settings = {
        "quant_format": "QDQ", "activation_type": "QInt8", "weight_type": "QInt8",
        "per_channel": True, "reduce_range": False, "op_types_to_quantize": list(WEIGHTED_OPS),
        "calibration_method": args.calibration_method, "calibration_batch_size": args.batch_size,
        "calibration_last_batch_policy": "allow smaller final batch" if dynamic_batch else "require complete fixed batch",
        "calibration_provider": "CPUExecutionProvider",
        "extra_options": {
            "ActivationSymmetric": True, "WeightSymmetric": True,
            "CalibTensorRangeSymmetric": True, "QuantizeBias": False,
            "DedicatedQDQPair": True, "MatMulConstBOnly": True,
            "OpTypesToExcludeOutputQuantization": list(WEIGHTED_OPS),
            "QDQOpTypePerChannelSupportToAxis": {"MatMul": 1},
        },
    }
    if args.calibration_method == "percentile":
        settings["extra_options"]["CalibPercentile"] = args.percentile
    methods = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
               "percentile": CalibrationMethod.Percentile}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aibmt-ptq-", dir=str(output.parent)) as temporary:
        temporary = Path(temporary)
        named_fp32 = temporary / "named.fp32.onnx"
        prepared_fp32 = temporary / "shaped.fp32.onnx"
        temporary_qdq = temporary / "model.qdq.onnx"
        onnx.save(original, str(named_fp32))
        # Shape inference without ORT-specific graph fusions; keep the source
        # model semantics and TensorRT parser-visible standard ONNX operators.
        quant_pre_process(str(named_fp32), str(prepared_fp32), skip_optimization=True, skip_symbolic_shape=True)
        quantize_static(
            str(prepared_fp32), str(temporary_qdq), reader,
            quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
            per_channel=True, reduce_range=False, op_types_to_quantize=list(WEIGHTED_OPS),
            nodes_to_quantize=[item["name"] for item in targets],
            calibrate_method=methods[args.calibration_method], calibration_providers=["CPUExecutionProvider"],
            extra_options=settings["extra_options"],
        )
        calibrated_images = reader.total_images_read
        if calibrated_images != reader.manifest["image_count"]:
            raise ValueError("Calibration did not consume the complete fixed sample list exactly once")
        quantized = onnx.load(str(temporary_qdq))
        audit = audit_qdq(quantized, targets, onnx)
        smoke = calibration_smoke(args.onnx, temporary_qdq, reader, args.smoke_batches, ort)
        manifest = {
            "schema": "aibmt.int8-qdq.v1", "model_variant": args.model_variant,
            "resolution": args.resolution, "source_models": source_files,
            "source_model_sha256": source_files[0]["sha256"],
            "output_model": output.name, "output_model_sha256": sha256_file(temporary_qdq),
            "calibration_manifest": str(args.calibration_manifest.resolve()),
            "calibration_manifest_sha256": sha256_file(args.calibration_manifest),
            "calibration_images_used": calibrated_images,
            "dataset": reader.manifest["dataset"], "preprocessing": reader.manifest["preprocessing"],
            "evaluation_overlap_check": reader.manifest["evaluation_overlap_check"],
            "quantization": settings, "structural_audit": audit, "calibration_smoke": smoke,
            "versions": {"python": sys.version.split()[0], "onnx": onnx.__version__,
                         "onnxruntime": ort.__version__, "numpy": np.__version__},
            "implementation_sha256": {"quantize_int8.py": sha256_file(__file__),
                                      "common/preprocess.py": sha256_file(Path(__file__).resolve().parents[1] / "common" / "preprocess.py")},
            "quality_validation": {"status": "not_performed", "required": "Held-out FP32 and TensorRT INT8 top-1 accuracy on the same evaluation images"},
            "tensorrt_validation": {"status": "not_performed", "required": "Target-device parser/build, engine INT8 inspection, and actual inference"},
        }
        identity = {"source_models": source_files, "calibration_manifest_sha256": manifest["calibration_manifest_sha256"],
                    "model_variant": args.model_variant, "resolution": args.resolution, "quantization": settings}
        manifest["calibration_identity_sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        # No successful-looking final artifact is published until calibration,
        # structural inspection, and numerical smoke execution have all passed.
        os.replace(str(temporary_qdq), str(output))
        sidecar.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Created calibrated INT8 Q/DQ: {}".format(output))
    print("Provenance: {}".format(sidecar))
    print("Held-out accuracy and target TensorRT INT8 execution still require validation.")
    return sidecar


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        quantize(args)
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Release copy prepared by the AI-MicroBMT authors. Source fingerprint and changes are described in deployment/source_manifest.csv and deployment/README.md.
