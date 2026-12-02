"""Build local TensorRT 10/11 classification engines with auditable precision.

Only the standard library is imported until after argument parsing. --dry-run
checks ONNX and profiles on CPU; it never imports TensorRT or opens CUDA.
"""
import argparse
import ctypes
import ctypes.util
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


class BuildError(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def profile_shapes(shape, height, width, minimum=1, optimum=32, maximum=32):
    """Validate the supplied graph shape; never rewrite a static ONNX batch."""
    if len(shape) != 4 or shape[1] != 3:
        raise BuildError("Expected a single NCHW input [N,3,H,W], got {}".format(shape))
    if minimum != 1 or not minimum <= optimum <= maximum or maximum < 1:
        raise BuildError("Profiles require min-batch=1 and 1 <= opt-batch <= max-batch.")
    if height < 1 or width < 1:
        raise BuildError("Height and width must be positive.")
    if height != width:
        raise BuildError("This classification adapter requires square resolution: height must equal width.")
    for declared, requested, label in zip(shape[2:], [height, width], ["height", "width"]):
        if not isinstance(declared, int) or declared <= 0:
            raise BuildError("Only batch may be dynamic; export this variant with fixed {}={} before building.".format(label, requested))
        if declared != requested:
            raise BuildError("ONNX {}={} differs from requested {}.".format(label, declared, requested))
    batch = shape[0]
    if isinstance(batch, int) and batch > 0 and (minimum, optimum, maximum) != (batch, batch, batch):
        raise BuildError("ONNX has fixed batch {}. Use --opt-batch 1 --max-batch 1 for a batch-1 model, "
                         "or supply a separately exported and verified dynamic-batch model; graph shapes are never patched.".format(batch))
    return {key: [batch, 3, height, width]
            for key, batch in [("min", minimum), ("opt", optimum), ("max", maximum)]}


def _shape(value):
    return [int(d.dim_value) if d.HasField("dim_value") and d.dim_value > 0 else
            (d.dim_param if d.HasField("dim_param") and d.dim_param else -1)
            for d in value.type.tensor_type.shape.dim]


def inspect_onnx(path, precision, height, width, minimum=1, optimum=32, maximum=32):
    try:
        import onnx
        import numpy as np
        from onnx import numpy_helper
    except ImportError as exc:
        raise BuildError("ONNX preflight needs onnx and numpy in this Python environment: {}".format(exc))
    path = Path(path).resolve()
    if not path.is_file():
        raise BuildError("ONNX file does not exist: {}".format(path))
    header = onnx.load(str(path), load_external_data=False)
    if header.functions or any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                               for n in header.graph.node for a in n.attribute):
        raise BuildError("This classification recipe requires a flat graph without local functions/control-flow subgraphs.")
    tensors = list(header.graph.initializer)
    for node in header.graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                tensors.append(attr.t)
            elif attr.type == onnx.AttributeProto.TENSORS:
                tensors.extend(attr.tensors)
    external = {}
    for tensor in tensors:
        entries = {entry.key: entry.value for entry in tensor.external_data}
        if entries.get("location"):
            location = entries["location"]
            target = (path.parent / location).resolve()
            external[location] = {"path": str(target), "sha256": sha256(target)}
    onnx.checker.check_model(str(path))
    model = onnx.load(str(path), load_external_data=True)
    graph = model.graph
    initializer_names = {t.name for t in graph.initializer}
    inputs = [v for v in graph.input if v.name not in initializer_names]
    if len(inputs) != 1 or len(graph.output) != 1:
        raise BuildError("Expected exactly one image input and one classification output.")
    inp, out = inputs[0], graph.output[0]
    for value in [inp, out]:
        if value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise BuildError("External I/O must remain FP32: {}".format(value.name))
    in_shape, out_shape = _shape(inp), _shape(out)
    profile = profile_shapes(in_shape, height, width, minimum, optimum, maximum)
    if len(out_shape) != 2 or out_shape[1] != 1000:
        raise BuildError("Expected [N,1000] classification output, got {}".format(out_shape))
    if isinstance(out_shape[0], int) and out_shape[0] > 0 and (minimum != out_shape[0] or maximum != out_shape[0]):
        raise BuildError("Output batch is fixed and does not support the requested profile.")
    allowed = {onnx.TensorProto.FLOAT, onnx.TensorProto.INT32, onnx.TensorProto.INT64, onnx.TensorProto.BOOL}
    if precision == "int8":
        allowed.add(onnx.TensorProto.INT8)
    typed = [(v.name, v.type.tensor_type.elem_type) for v in list(graph.input) + list(graph.output) + list(graph.value_info)
             if v.type.HasField("tensor_type")]
    typed += [(t.name, t.data_type) for t in graph.initializer]
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        for attr in node.attribute:
            attribute_tensors = [attr.t] if attr.type == onnx.AttributeProto.TENSOR else list(attr.tensors) if attr.type == onnx.AttributeProto.TENSORS else []
            typed.extend((node.name or node.op_type, tensor.data_type) for tensor in attribute_tensors)
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    typed.append((node.name or node.output[0], attr.t.data_type))
                    constants[node.output[0]] = numpy_helper.to_array(attr.t)
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to":
                    typed.append((node.name or node.output[0], int(attr.i)))
    disallowed = [(name, onnx.TensorProto.DataType.Name(dtype)) for name, dtype in typed if dtype and dtype not in allowed]
    if disallowed:
        raise BuildError("Unexpected data types for {} recipe (no FP16/BF16/FP8): {}".format(precision, disallowed[:10]))
    quantizers = [n for n in graph.node if n.op_type == "QuantizeLinear"]
    dequantizers = [n for n in graph.node if n.op_type == "DequantizeLinear"]
    integer_ops = [n.op_type for n in graph.node if n.op_type in ("QLinearConv", "QLinearMatMul", "ConvInteger", "MatMulInteger")]
    if integer_ops:
        raise BuildError("Use explicit QuantizeLinear/DequantizeLinear ONNX, not QOperator format: {}".format(integer_ops[:5]))
    if precision == "fp32" and (quantizers or dequantizers):
        raise BuildError("FP32 recipe rejects quantized Q/DQ graphs.")
    if precision == "int8":
        if not quantizers or not dequantizers:
            raise BuildError("INT8 requires a calibrated explicit Q/DQ ONNX model; a builder flag cannot supply calibration.")
        quantized_outputs = {n.output[0] for n in quantizers}
        dq_inputs = {n.input[0] for n in dequantizers}
        if not quantized_outputs.issubset(dq_inputs):
            raise BuildError("Each QuantizeLinear output must feed a DequantizeLinear node in this Q/DQ recipe.")
        for node in quantizers + dequantizers:
            label = node.name or node.output[0]
            if node.domain not in ("", "ai.onnx") or len(node.input) < 3 or node.input[1] not in constants or node.input[2] not in constants:
                raise BuildError("Q/DQ needs constant FP32 scales and explicit signed INT8 zero points: {}".format(label))
            scale, zero = constants[node.input[1]], constants[node.input[2]]
            if scale.dtype != np.float32 or not scale.size or not np.isfinite(scale).all() or not (scale > 0).all():
                raise BuildError("Q/DQ scale must be finite, positive FP32: {}".format(label))
            if zero.dtype != np.int8 or not zero.size or not (zero == 0).all():
                raise BuildError("TensorRT INT8 recipe requires signed symmetric zero points: {}".format(label))
            if node.op_type == "DequantizeLinear" and node.input[0] not in quantized_outputs:
                value = constants.get(node.input[0])
                if value is None or value.dtype != np.int8:
                    raise BuildError("DequantizeLinear must consume QuantizeLinear output or INT8 weights: {}".format(label))
    return {"path": str(path), "sha256": sha256(path), "external_data": external,
            "onnx_version": onnx.__version__, "ir_version": model.ir_version,
            "opsets": {v.domain or "ai.onnx": v.version for v in model.opset_import},
            "input": {"name": inp.name, "dtype": "float32", "shape": in_shape},
            "output": {"name": out.name, "dtype": "float32", "shape": out_shape},
            "optimization_profile": profile,
            "qdq": {"quantize_linear_count": len(quantizers), "dequantize_linear_count": len(dequantizers),
                    "signed_symmetric_constants_verified": precision == "int8"},
            "limits": "Structural validation is not an accuracy test or proof that changing batch size preserves model semantics."}


def precision_evidence(information):
    """Read only explicit type/precision fields inside Layers (TRT 10 and 11).

    Names, tactic strings, metadata, and top-level I/O never count as evidence.
    Tensor formats demonstrate INT8 representations, not every kernel operation.
    """
    layers = information.get("Layers", []) if isinstance(information, dict) else []
    rows = []
    def fields(value, prefix=""):
        result = []
        if isinstance(value, dict):
            for key, child in value.items():
                name = (prefix + "." + key).strip(".")
                normalized = key.lower().replace(" ", "")
                if (normalized in ("datatype", "format/datatype", "precision") or
                    (normalized == "type" and any(label in prefix.lower() for label in ("weight", "constant")))) and isinstance(child, str):
                    result.append({"field": name, "value": child})
                elif isinstance(child, (dict, list)):
                    result.extend(fields(child, name))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                result.extend(fields(child, "{}[{}]".format(prefix, index)))
        return result
    for index, layer in enumerate(layers):
        if not isinstance(layer, dict):
            continue
        details = fields(layer)
        kinds = set()
        for detail in details:
            value = detail["value"].upper()
            if re.search(r"\b(INT8|SIGNED INT8|I8)\b", value):
                kinds.add("INT8")
            if re.search(r"\b(FLOAT|FLOAT32|FP32)\b", value):
                kinds.add("FP32")
            if re.search(r"\b(HALF|FLOAT16|FP16|BF16|BFLOAT16|FP8|FLOAT8|INT4|FP4|TF32)\b", value):
                kinds.add("UNEXPECTED_REDUCED_TYPE")
        layer_type = str(layer.get("LayerType", layer.get("ParameterType", "")))
        compute = bool(re.search(r"conv|gemm|matmul|matrixmultiply|fullyconnected", layer_type, re.IGNORECASE))
        operand_evidence = [d for d in details if re.search(r"\b(INT8|I8)\b", d["value"], re.IGNORECASE) and
                            (d["field"].lower() == "precision" or
                             d["field"].lower().startswith(("inputs", "weights", "constants")))]
        rows.append({"index": index, "name": layer.get("Name", str(index)), "layer_type": layer_type,
                     "types": sorted(kinds), "evidence": details,
                     "recognized_compute_layer": compute,
                     "int8_compute_operand_evidence": operand_evidence if compute else []})
    return {"layer_count": len(layers), "layers_with_int8_evidence": sum("INT8" in row["types"] for row in rows),
            "compute_layers_with_int8_evidence": sum(bool(row["int8_compute_operand_evidence"]) for row in rows),
            "layers_with_fp32_evidence": sum("FP32" in row["types"] for row in rows),
            "layers_with_unexpected_reduced_types": sum("UNEXPECTED_REDUCED_TYPE" in row["types"] for row in rows),
            "layers_without_recognized_precision": sum(not row["types"] for row in rows), "layers": rows,
            "interpretation": "INT8 compute evidence requires a recognized Conv/Gemm/MatMul/FC layer with INT8 input/weight/constant or explicit precision, not a Q/DQ/reformat layer or external I/O. This establishes reported INT8 compute operands, not an instruction trace or an all-INT8 engine. Counts can overlap for mixed layers; FP32 fallback is deliberate."}


class CudaDevice:
    """Minimal CUDA calls through the installed shared libraries; no PyCUDA."""
    def __init__(self, device, runtime_path=None):
        candidates = [runtime_path] if runtime_path else []
        if not runtime_path:
            candidates += [ctypes.util.find_library("cudart")]
            if os.name == "nt":
                for base in [Path(os.environ.get("CUDA_PATH", "C:/nonexistent")) / "bin", Path(sys.prefix) / "Library/bin"]:
                    candidates += [str(p) for p in base.glob("cudart64*.dll")]
                candidates += ["cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"]
            else:
                candidates += ["libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"]
                for pattern in ["/usr/local/cuda*/lib64/libcudart.so*", "/usr/local/cuda*/targets/*/lib/libcudart.so*"]:
                    import glob
                    candidates += glob.glob(pattern)
            for base in [Path(p) for p in sys.path if p]:
                for suffix in ["nvidia/cuda_runtime/lib", "nvidia/cuda_runtime/bin"]:
                    candidates += [str(p) for p in (base / suffix).glob("*cudart*") if p.is_file()]
        loader = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL
        errors = []
        self.runtime = None
        for candidate in dict.fromkeys(v for v in candidates if v):
            try:
                self.runtime = loader(str(candidate))
                self.runtime_path = str(candidate)
                break
            except OSError as exc:
                errors.append(str(exc))
        if self.runtime is None:
            raise BuildError("Cannot load CUDA runtime. Supply --cuda-runtime with the installed libcudart.so / cudart DLL path. " + "; ".join(errors[-2:]))
        self.runtime.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.runtime.cudaGetErrorString.restype = ctypes.c_char_p
        self._call("cudaSetDevice", [ctypes.c_int], device)
        active = ctypes.c_int()
        self._call("cudaGetDevice", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(active))
        if active.value != device:
            raise BuildError("CUDA selected an unexpected device.")
        driver_version, runtime_version = ctypes.c_int(), ctypes.c_int()
        self._call("cudaDriverGetVersion", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(driver_version))
        self._call("cudaRuntimeGetVersion", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(runtime_version))
        major, minor = ctypes.c_int(), ctypes.c_int()
        for output, attribute in [(major, 75), (minor, 76)]:
            self._call("cudaDeviceGetAttribute", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.byref(output), attribute, device)
        driver = loader("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        name = ctypes.create_string_buffer(256)
        fn = driver.cuDeviceGetName
        fn.argtypes, fn.restype = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int], ctypes.c_int
        if fn(name, len(name), device):
            raise BuildError("Cannot query CUDA device name.")
        self.info = {"ordinal": device, "name": name.value.decode("utf-8", "replace"),
                     "compute_capability": [major.value, minor.value],
                     "cuda_runtime_version": runtime_version.value, "cuda_driver_api_version": driver_version.value,
                     "cuda_runtime_library": self.runtime_path}
        # Physical identity makes batch-build resume checks stricter than a
        # product name/compute-capability match. Optional for older runtimes.
        if hasattr(self.runtime, "cudaDeviceGetUuid"):
            identifier = (ctypes.c_ubyte * 16)()
            self._call("cudaDeviceGetUuid", [ctypes.c_void_p, ctypes.c_int], ctypes.byref(identifier), device)
            self.info["uuid"] = bytes(identifier).hex()
        if hasattr(self.runtime, "cudaDeviceGetPCIBusId"):
            pci = ctypes.create_string_buffer(64)
            self._call("cudaDeviceGetPCIBusId", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int], pci, len(pci), device)
            self.info["pci_bus_id"] = pci.value.decode("ascii")

    def _call(self, name, argtypes, *args):
        fn = getattr(self.runtime, name)
        fn.argtypes, fn.restype = argtypes, ctypes.c_int
        result = fn(*args)
        if result:
            description = self.runtime.cudaGetErrorString(result)
            raise BuildError("{}: {} ({})".format(name, description.decode("utf-8", "replace") if description else "CUDA error", result))


def make_parser(precision):
    parser = argparse.ArgumentParser(description="Build a local TensorRT {} classification engine (strong typing, TF32 disabled).".format(precision.upper()))
    parser.add_argument("--onnx", required=True, type=Path, help="FP32 ONNX, or calibrated explicit INT8 Q/DQ ONNX for the INT8 entry point")
    parser.add_argument("--engine", required=True, type=Path, help="Output engine.plan; audit sidecars are written beside it")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal after CUDA_VISIBLE_DEVICES filtering (default: 0)")
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--opt-batch", type=int, default=32)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--workspace-mib", type=int, default=2048)
    parser.add_argument("--optimization-level", type=int, choices=range(6), default=3)
    parser.add_argument("--timing-cache", type=Path, help="Optional cache scoped to this target and software/configuration; incompatible caches fail")
    parser.add_argument("--cuda-runtime", help="Optional explicit CUDA runtime shared-library path; no PyCUDA dependency")
    parser.add_argument("--model-variant", default="", help="Audit label, e.g. mobilenetv2_relu")
    parser.add_argument("--calibration-manifest", type=Path, help="INT8 Q/DQ output provenance manifest (not a legacy TensorRT calibrator cache)")
    parser.add_argument("--int8-evidence", choices=["require", "warn"], default="require",
                        help="INT8 engine must show internal INT8 layer evidence by default; warn keeps an explicitly unverified result")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only ONNX/profile/QDQ preflight; no TensorRT, CUDA, or engine generation")
    parser.add_argument("--force", action="store_true", help="Replace existing engine and its audit sidecars")
    parser.add_argument("--verbose", action="store_true", help="TensorRT verbose console and saved build log")
    return parser


def _environment():
    release = Path("/etc/nv_tegra_release")
    driver = Path("/proc/driver/nvidia/version")
    driver_version = driver.read_text().strip() if driver.is_file() else None
    if driver_version is None:
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=5)
            if result.returncode == 0:
                driver_version = sorted(set(result.stdout.strip().splitlines()))
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
            "system": platform.system(), "machine": platform.machine(),
            "nvidia_driver_version": driver_version,
            "jetson_l4t_release": release.read_text().strip() if release.is_file() else None,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE")}


def _build(args, precision, manifest):
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise BuildError("TensorRT Python bindings are unavailable. Use the target's supported TensorRT installation. Jetson must retain its JetPack-matched package. {}".format(exc))
    match = re.match(r"(\d+)\.", trt.__version__)
    major = int(match.group(1)) if match else 0
    if major not in (10, 11):
        raise BuildError("This recipe targets TensorRT 10.x/11.x; detected {}.".format(trt.__version__))
    if major == 11 and manifest["environment"]["jetson_l4t_release"]:
        raise BuildError("TensorRT 11.x is not supported by the current JetPack release guidance; use the JetPack-matched TensorRT 10.x stack on Orin/Thor.")
    cuda = CudaDevice(args.device, args.cuda_runtime)
    manifest["environment"].update({"tensorrt": trt.__version__, "device": cuda.info})
    log_path = Path(str(args.engine) + ".build.log")
    with log_path.open("w", encoding="utf-8") as log_handle:
        class Logger(trt.ILogger):
            def __init__(self):
                super().__init__()
            def log(self, severity, message):
                if not log_handle.closed:
                    log_handle.write("[{}] {}\n".format(severity, message))
                    log_handle.flush()
                if args.verbose or severity <= trt.Logger.WARNING:
                    print("[TensorRT {}] {}".format(severity, message), file=sys.stderr)
        logger = Logger()
        trt.init_libnvinfer_plugins(logger, "")
        builder = trt.Builder(logger)
        flags = (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)) if major == 10 else 0
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(args.onnx.resolve())):
            raise BuildError("ONNX parser failed:\n" + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        if network.num_inputs != 1 or network.num_outputs != 1:
            raise BuildError("Parsed TensorRT network does not have exactly one input/output.")
        inp, out = network.get_input(0), network.get_output(0)
        for tensor in [inp, out]:
            if tensor.dtype != trt.DataType.FLOAT:
                raise BuildError("Parsed network I/O is not FP32: {}".format(tensor.name))
            tensor.allowed_formats = 1 << int(trt.TensorFormat.LINEAR)
        shape = list(inp.shape)
        profile = profile_shapes(shape, args.height, args.width, args.min_batch, args.opt_batch, args.max_batch)
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        if config.get_flag(trt.BuilderFlag.TF32):
            raise BuildError("Failed to disable TF32.")
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        config.builder_optimization_level = args.optimization_level
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mib * 1024 * 1024)
        if any(v < 0 for v in shape):
            optimization = builder.create_optimization_profile()
            # Python set_shape is a mutator returning None on success, unlike
            # the C++ bool setter. Validate the profile and read back its shapes.
            accepted = optimization.set_shape(inp.name, profile["min"], profile["opt"], profile["max"])
            observed_profile = [list(value) for value in optimization.get_shape(inp.name)]
            if accepted is False or not optimization or observed_profile != [profile[key] for key in ("min", "opt", "max")]:
                raise BuildError("TensorRT rejected input profile shapes.")
            if config.add_optimization_profile(optimization) < 0:
                raise BuildError("TensorRT rejected the optimization profile.")
        cache_key = {"tensorrt": trt.__version__, "system": platform.system(), "machine": platform.machine(),
                     "device_name": cuda.info["name"], "compute_capability": cuda.info["compute_capability"],
                     "cuda_runtime_version": cuda.info["cuda_runtime_version"], "cuda_driver_api_version": cuda.info["cuda_driver_api_version"],
                     "nvidia_driver_version": manifest["environment"]["nvidia_driver_version"],
                     "precision": precision, "tf32": False, "workspace_mib": args.workspace_mib,
                     "optimization_level": args.optimization_level, "profile": profile}
        cache = None
        if args.timing_cache:
            cache_meta = Path(str(args.timing_cache) + ".manifest.json")
            cache_data = b""
            if args.timing_cache.exists():
                if not cache_meta.is_file():
                    raise BuildError("Existing timing cache has no compatibility manifest; use a new cache path.")
                previous = json.loads(cache_meta.read_text(encoding="utf-8"))
                if previous.get("compatibility") != cache_key or previous.get("sha256") != sha256(args.timing_cache):
                    raise BuildError("Timing-cache environment/configuration/hash mismatch; use a new cache path.")
                cache_data = args.timing_cache.read_bytes()
            cache = config.create_timing_cache(cache_data)
            if cache is None or not config.set_timing_cache(cache, False):
                raise BuildError("TensorRT rejected timing-cache compatibility (ignore_mismatch=False).")
            manifest["timing_cache"] = {"path": str(args.timing_cache.resolve()), "input_sha256": hashlib.sha256(cache_data).hexdigest(),
                                        "compatibility": cache_key, "ignore_mismatch": False}
        started = time.monotonic()
        serialized = builder.build_serialized_network(network, config)
        manifest["build_seconds"] = time.monotonic() - started
        if serialized is None:
            raise BuildError("TensorRT engine build failed; inspect {}.".format(log_path))
        engine_bytes = bytes(serialized)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(engine_bytes)
        if engine is None:
            raise BuildError("Newly built engine could not be deserialized on its build device.")
        io = []
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_dtype(name) != trt.DataType.FLOAT or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR:
                raise BuildError("Engine external tensor must be FP32 LINEAR: {}".format(name))
            if engine.get_tensor_location(name) != trt.TensorLocation.DEVICE or engine.is_shape_inference_io(name):
                raise BuildError("Engine must have device-resident image/logit tensors, not shape I/O: {}".format(name))
            io.append({"name": name, "mode": str(engine.get_tensor_mode(name)), "dtype": str(engine.get_tensor_dtype(name)),
                       "shape": list(engine.get_tensor_shape(name)), "format": str(engine.get_tensor_format(name))})
        context = engine.create_execution_context()
        if context is None:
            raise BuildError("Cannot create execution context for profile/inspector validation.")
        observed_shapes = {}
        for batch in sorted(set([args.min_batch, args.opt_batch, args.max_batch])):
            actual = [batch, 3, args.height, args.width]
            if any(v < 0 for v in shape) and not context.set_input_shape(inp.name, actual):
                raise BuildError("Engine rejects requested batch {}.".format(batch))
            actual_out = list(context.get_tensor_shape(out.name))
            if actual_out != [batch, 1000]:
                raise BuildError("Engine output for batch {} is {}, expected [N,1000].".format(batch, actual_out))
            observed_shapes[str(batch)] = actual_out
        if any(v < 0 for v in shape):
            context.set_input_shape(inp.name, profile["opt"])
        inspector = engine.create_engine_inspector()
        inspector.execution_context = context
        information = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        evidence = precision_evidence(information)
        evidence.update({"requested_recipe": precision, "inspection_input_shape": profile["opt"], "tf32_enabled": False,
                         "strongly_typed": True, "engine_sha256": hashlib.sha256(engine_bytes).hexdigest()})
        failure = None
        if not evidence["layer_count"]:
            failure = "Detailed engine inspector contains no layer evidence."
        elif evidence["layers_with_unexpected_reduced_types"]:
            failure = "Inspector reports unexpected reduced-precision types; inspect the layer evidence."
        elif precision == "fp32" and evidence["layers_with_int8_evidence"]:
            failure = "FP32 engine unexpectedly reports INT8 layer tensor types."
        elif precision == "fp32" and not evidence["layers_with_fp32_evidence"]:
            failure = "Detailed engine inspector contains no recognized FP32 evidence."
        elif precision == "int8" and not evidence["compute_layers_with_int8_evidence"]:
            evidence["status"] = "unverified_int8"
            if args.int8_evidence == "require":
                failure = "No recognized Conv/Gemm/MatMul/FC INT8 operand evidence was exposed by the detailed engine inspector."
            else:
                print("WARNING: INT8 evidence is unresolved; engine must not be reported as verified INT8.", file=sys.stderr)
        else:
            evidence["status"] = "int8_evidence_present" if precision == "int8" else "fp32_recipe_verified"
        if failure:
            evidence["status"] = "failed_precision_verification"
        write_json(str(args.engine) + ".inspector.json", information)
        write_json(str(args.engine) + ".precision.json", evidence)
        manifest["engine_io"] = io
        manifest["output_shape_checks"] = observed_shapes
        manifest["precision_verification"] = {k: v for k, v in evidence.items() if k != "layers"}
        if failure:
            raise BuildError(failure + " Audit JSON was saved; no new engine is published.")
        temporary = Path(str(args.engine) + ".tmp")
        temporary.write_bytes(engine_bytes)
        temporary.replace(args.engine)
        manifest["engine"] = {"path": str(args.engine.resolve()), "sha256": sha256(args.engine), "bytes": len(engine_bytes)}
        if args.timing_cache:
            args.timing_cache.parent.mkdir(parents=True, exist_ok=True)
            args.timing_cache.write_bytes(bytes(config.get_timing_cache().serialize()))
            cache_digest = sha256(args.timing_cache)
            write_json(str(args.timing_cache) + ".manifest.json", {"compatibility": cache_key, "sha256": cache_digest})
            manifest["timing_cache"]["output_sha256"] = cache_digest
        manifest["artifacts"] = {suffix: {"path": str(Path(str(args.engine) + suffix).resolve()), "sha256": sha256(str(args.engine) + suffix)}
                                 for suffix in [".inspector.json", ".precision.json"]}
        # Destroy TensorRT objects while the custom logger and its file are alive.
        del inspector, context, engine, runtime, serialized, parser, network, config, builder


def run(precision, argv=None):
    args = make_parser(precision).parse_args(argv)
    manifest = None
    outputs_checked = False
    try:
        if args.device < 0 or args.workspace_mib < 1:
            raise BuildError("Device ordinal must be nonnegative and workspace MiB positive.")
        model = inspect_onnx(args.onnx, precision, args.height, args.width, args.min_batch, args.opt_batch, args.max_batch)
        manifest = {"schema_version": 1, "status": "preflight_passed", "recipe": precision,
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "model": model,
                    "environment": _environment(), "build_script_sha256": sha256(__file__),
                    "configuration": {"strongly_typed": True, "tf32": False, "fp16": False,
                                      "workspace_mib": args.workspace_mib, "optimization_level": args.optimization_level,
                                      "device_ordinal": args.device, "model_variant": args.model_variant,
                                      "int8_evidence_policy": args.int8_evidence},
                    "compatibility": "Build separately on each target GPU/Orin/Thor using its installed supported TensorRT/CUDA/JetPack. No hardware/version compatibility flags are enabled.",
                    "validation_limits": "No inference, accuracy, latency, or throughput was measured by this builder. Batch shape checks do not prove numerical equivalence."}
        if args.calibration_manifest:
            metadata = json.loads(args.calibration_manifest.read_text(encoding="utf-8"))
            if precision == "int8" and (metadata.get("schema") != "aibmt.int8-qdq.v1" or
                                        metadata.get("output_model_sha256") != model["sha256"]):
                raise BuildError("Calibration provenance must be an aibmt.int8-qdq.v1 manifest whose output_model_sha256 matches this Q/DQ ONNX.")
            if precision == "int8" and (metadata.get("resolution") != args.height or args.height != args.width):
                raise BuildError("Calibration provenance resolution does not match the selected square input resolution.")
            if precision == "int8" and args.model_variant and metadata.get("model_variant") != args.model_variant:
                raise BuildError("--model-variant disagrees with the Q/DQ calibration provenance.")
            if precision == "int8" and not args.model_variant:
                manifest["configuration"]["model_variant"] = metadata.get("model_variant", "")
            manifest["calibration_provenance"] = {"path": str(args.calibration_manifest.resolve()), "sha256": sha256(args.calibration_manifest), "metadata": metadata}
        elif precision == "int8":
            raise BuildError("INT8 requires --calibration-manifest pointing to the calibrated Q/DQ ONNX provenance JSON.")
        protected = {args.onnx.resolve()}
        protected.update(Path(item["path"]).resolve() for item in model["external_data"].values())
        if args.calibration_manifest:
            protected.add(args.calibration_manifest.resolve())
        outputs = [args.engine] + [Path(str(args.engine) + suffix) for suffix in
                                  [".manifest.json", ".inspector.json", ".precision.json", ".build.log", ".failed.json", ".tmp"]]
        if args.timing_cache:
            outputs += [args.timing_cache, Path(str(args.timing_cache) + ".manifest.json")]
        resolved_outputs = [path.resolve() for path in outputs]
        if protected.intersection(resolved_outputs) or len(set(resolved_outputs)) != len(resolved_outputs):
            raise BuildError("Output paths collide with source artifacts or another output; choose separate engine/cache paths.")
        outputs_checked = True
        if args.dry_run:
            print(json.dumps(manifest, indent=2, ensure_ascii=False))
            return 0
        artifacts = [args.engine] + [Path(str(args.engine) + suffix) for suffix in [".manifest.json", ".inspector.json", ".precision.json", ".build.log"]]
        if not args.force and any(path.exists() for path in artifacts):
            raise BuildError("Output already exists; choose a new --engine or explicitly use --force.")
        args.engine.parent.mkdir(parents=True, exist_ok=True)
        _build(args, precision, manifest)
        manifest["artifacts"][".build.log"] = {"path": str(Path(str(args.engine) + ".build.log").resolve()), "sha256": sha256(str(args.engine) + ".build.log")}
        manifest["status"] = "built" if manifest["precision_verification"]["status"] != "unverified_int8" else "built_unverified_int8"
        write_json(str(args.engine) + ".manifest.json", manifest)
        print(json.dumps({"status": manifest["status"], "engine": manifest["engine"], "precision": manifest["precision_verification"]["status"]}, indent=2))
        return 0
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        if manifest is not None and not args.dry_run and outputs_checked:
            manifest["status"] = "failed"
            manifest["error"] = str(exc)
            # Keep a previous successful manifest intact on a refused overwrite.
            write_json(str(args.engine) + ".failed.json", manifest)
        return 2
