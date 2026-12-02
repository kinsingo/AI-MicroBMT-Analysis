#!/usr/bin/env python3
"""Convert the repository's ONNX models to calibrated Core ML W8A8 bundles.

Each model runs in an isolated worker. A failed conversion never publishes a
successful manifest entry, and --resume checks source/data/tool fingerprints.
No ONNX Runtime dependency is used, including for the ONNX reference check.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import fnmatch
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

from coreml_task_profiles import (calibration_fingerprint, get_profile,
                                  image_paths, preprocess_image)

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(item.relative_to(path).as_posix().encode())
            digest.update(b"\0")
            digest.update(sha256(item).encode())
    return digest.hexdigest()


def pipeline_hashes() -> dict:
    names = ("compile_coreml_w8a8.py", "coreml_task_profiles.py", "coreml_precision.py",
             "coreml_quantization.py", "onnx_torch_bridge.py", "onnx_reference.py")
    return {name: sha256(Path(__file__).parent / name) for name in names
            if (Path(__file__).parent / name).is_file()}


def model_fingerprint(settings: dict, source_hash: str) -> str:
    return hashlib.sha256(json.dumps({**settings, "source_sha256": source_hash}, sort_keys=True).encode()).hexdigest()


def tool_versions() -> dict:
    names = ("coremltools", "torch", "torchvision", "onnx", "onnx2torch", "numpy",
             "opencv-python-headless", "protobuf")
    result = {name: importlib.metadata.version(name) for name in names}
    result.update(python=platform.python_version(), macos=platform.mac_ver()[0],
                  architecture=platform.machine())
    result["xcode"] = subprocess.check_output(["xcodebuild", "-version"], text=True).strip()
    return result


def event(message: str) -> None:
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


def prepare_cache(profile, paths: list[Path], digest: str, root: Path) -> Path:
    """Disk-backed NCHW cache; detection's 4.69 GiB is not a Python heap list."""
    import numpy as np
    directory = root / ".cache-coreml" / profile.task
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{digest}_{len(paths)}.npy"
    if target.exists():
        cached = np.load(target, mmap_mode="r")
        if cached.shape == (len(paths), *profile.input_shape[1:]) and cached.dtype == np.float32:
            return target
        raise ValueError(f"Unexpected calibration cache shape/type: {target}")
    temporary = target.with_suffix(".tmp.npy")
    cache = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                     shape=(len(paths), *profile.input_shape[1:]))
    for index, path in enumerate(paths):
        cache[index] = preprocess_image(path, profile)[0]
        if (index + 1) % 128 == 0 or index + 1 == len(paths):
            event(f"{profile.task}: prepared calibration {index + 1}/{len(paths)}")
    cache.flush()
    del cache
    temporary.replace(target)
    return target


def replace_bundle(staged: Path, target: Path) -> None:
    """Only replace a bundle generated in this task's output directory."""
    previous = target.with_name(target.name + ".previous")
    if previous.exists():
        shutil.rmtree(previous)
    if target.exists():
        target.rename(previous)
    try:
        staged.rename(target)
    except BaseException:
        if previous.exists():
            previous.rename(target)
        raise
    if previous.exists():
        shutil.rmtree(previous)


def comparison(actual, expected) -> dict:
    import numpy as np
    if actual.shape != expected.shape:
        raise ValueError(f"Output shape mismatch: {actual.shape} versus {expected.shape}")
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError("Non-finite model output")
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    return {"max_absolute_error": float(np.abs(difference).max()),
            "mean_absolute_error": float(np.abs(difference).mean()),
            "rmse": float(np.sqrt(np.mean(difference ** 2))),
            "allclose_atol_1e-4_rtol_1e-3": bool(np.allclose(actual, expected, atol=1e-4, rtol=1e-3))}


def worker(request_path: Path) -> int:
    request = json.loads(request_path.read_text())
    source = Path(request["source"])
    output_dir = Path(request["output_dir"])
    work = request_path.parent
    result_path = work / "result.json"
    started = time.monotonic()
    result = {**request["entry"], "status": "failed"}
    # Core ML creates many temporary packages. Own their lifetime per worker.
    temporary_root = work / "tmp"
    temporary_root.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temporary_root)
    os.environ.setdefault("TQDM_DISABLE", "1")
    import tempfile
    tempfile.tempdir = None
    try:
        import coremltools as ct
        import numpy as np
        import onnx
        import torch
        from onnx_reference import make_reference_evaluator
        from onnx2torch import convert
        from coreml_quantization import compute_plan_report, quantize_w8a8
        from coreml_precision import compute_precision_for

        torch.set_num_threads(request["threads"])
        profile = get_profile(request["task"], Path(request["root"]))
        actual_scripts = pipeline_hashes()
        settings = dict(task=profile.task, versions=tool_versions(), scripts=actual_scripts,
                        preprocessing=profile.preprocessing,
                        calibration_sha256=result["calibration_sha256"],
                        calibration_samples=result["calibration_samples"],
                        reference_samples=request["reference_samples"],
                        calibration_op_group_size=request["calibration_op_group_size"],
                        activation_mode=request.get("activation_mode", "linear"))
        # Record what this worker actually loaded, even if a parent process was
        # started before a compatible pipeline fix was installed during a run.
        result["fingerprint"] = model_fingerprint(settings, result["source_sha256"])
        result["pipeline_scripts_sha256"] = actual_scripts
        if sha256(source) != result["source_sha256"]:
            raise ValueError("Source ONNX changed after this worker was requested")
        # Core ML requires a writable NumPy buffer. Copy-on-write mappings keep
        # the on-disk cache immutable without materializing all samples in RAM.
        cache = np.load(request["calibration_cache"], mmap_mode="c")
        # Writable copies avoid PyTorch's readonly NumPy warning for the trace.
        example = np.array(cache[0:1], copy=True)
        tensor = torch.from_numpy(example)
        event(f"{source.name}: checking ONNX and reconstructing its graph/weights")
        model = onnx.load(source)
        onnx.checker.check_model(model)
        if len(model.graph.input) != 1 or len(model.graph.output) != 1:
            raise ValueError("Expected exactly one ONNX input and one output")
        input_name, output_name = model.graph.input[0].name, model.graph.output[0].name
        dims = model.graph.input[0].type.tensor_type.shape.dim
        if len(dims) != 4:
            raise ValueError("Expected a four-dimensional NCHW input")
        for dimension, size in zip(dims, profile.input_shape):
            dimension.ClearField("dim_param")
            dimension.dim_value = size
        model.graph.output[0].type.tensor_type.shape.dim[0].ClearField("dim_param")
        model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1
        torch_model = convert(model).eval()
        with torch.inference_mode():
            torch_output = torch_model(tensor)
            if isinstance(torch_output, (tuple, list)):
                if len(torch_output) != 1:
                    raise ValueError("Unexpected multiple PyTorch outputs")
                torch_output = torch_output[0]
            expected = torch_output.detach().numpy()
            traced = torch.jit.trace(torch_model, tensor, strict=False)
        expected_shape = (1, 1000) if profile.task == "classification" else tuple(
            dimension.dim_value for dimension in model.graph.output[0].type.tensor_type.shape.dim)
        if tuple(expected.shape) != expected_shape:
            raise ValueError(f"Unexpected reconstructed output shape: {expected.shape}, expected {expected_shape}")
        result.update(input_name=input_name, input_shape=list(profile.input_shape),
                      output_name=output_name, output_shape=list(expected.shape),
                      input_dtype="float32", output_dtype="float32")

        # This check concerns graph conversion, not labeled accuracy evaluation.
        if request["reference_samples"]:
            event(f"{source.name}: checking original ONNX with ReferenceEvaluator (no ORT)")
            evaluator = make_reference_evaluator(model)
            reference_checks = []
            for index in range(min(request["reference_samples"], len(cache))):
                sample = np.array(cache[index:index + 1], copy=True)
                original = evaluator.run([output_name], {input_name: sample})[0]
                with torch.inference_mode():
                    reconstructed = torch_model(torch.from_numpy(sample)).detach().numpy()
                check = comparison(reconstructed, original)
                reference_checks.append(check)
                if not check["allclose_atol_1e-4_rtol_1e-3"]:
                    raise ValueError(f"ONNX to PyTorch parity check failed: {check}")
            result["onnx_to_torch_checks"] = reference_checks

        convert_options = dict(source="pytorch", convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS15,
            inputs=[ct.TensorType(name=input_name, shape=profile.input_shape, dtype=np.float32)],
            outputs=[ct.TensorType(name=output_name, dtype=np.float32)],
            compute_units=ct.ComputeUnit.CPU_ONLY)
        event(f"{source.name}: converting float32 Core ML reference")
        float_path = work / "float.mlpackage"
        float_model = ct.convert(traced, compute_precision=ct.precision.FLOAT32, **convert_options)
        float_model.save(str(float_path))
        result["float_package"] = str(float_path.relative_to(output_dir))
        float_output = float_model.predict({input_name: example})[output_name]
        check = comparison(float_output, expected)
        result["torch_to_float_coreml"] = check
        if not check["allclose_atol_1e-4_rtol_1e-3"]:
            raise ValueError(f"PyTorch to Core ML parity check failed: {check}")

        # Preserve numerically sensitive LayerNorm arithmetic in FP32. Weighted
        # operations remain FP16 before PTQ so the resulting model can use ANE.
        event(f"{source.name}: converting mixed compute base with protected float32 normalization")
        precision, precision_report = compute_precision_for(source)
        base = ct.convert(traced, compute_precision=precision, **convert_options)
        result["compute_precision_policy"] = precision_report
        result["compute_base_sample_comparison"] = comparison(
            base.predict({input_name: example})[output_name], float_output)
        base_path = work / "compute_base.mlpackage"
        base.save(str(base_path))
        result["compute_base_package"] = str(base_path.relative_to(output_dir))
        # The A8 transform must not quantize LayerNorm's variance+epsilon or
        # affine adds. Match names after the backend sanitizes Torch/MIL names.
        import re
        requested_normalization = {re.sub(r"[^A-Za-z0-9_]", "_", item["name"])
                                   for item in precision_report["fp32_operations"]}
        available_names = set()

        def collect_operation_names(block):
            for operation in block.operations:
                name = operation.attributes.get("name")
                if name:
                    available_names.update(name.immediateValue.tensor.strings.values)
                for child in operation.blocks:
                    collect_operation_names(child)

        for function in base.get_spec().mlProgram.functions.values():
            for block in function.block_specializations.values():
                collect_operation_names(block)
        normalization_exclusions = sorted(requested_normalization & available_names)
        precision_report["a8_excluded_normalization_operations"] = normalization_exclusions
        # Ordinary ndarray views over writable COW mappings satisfy Core ML's
        # buffer API without copying all calibration tensors into the heap.
        samples = [{input_name: np.asarray(cache[index:index + 1])} for index in range(len(cache))]
        event(f"{source.name}: calibrating all {len(samples)} images and quantizing W8A8")
        quantized, quantization = quantize_w8a8(base, samples,
            calibration_op_group_size=request["calibration_op_group_size"],
            activation_excluded_op_names=normalization_exclusions,
            activation_mode=request.get("activation_mode", "linear"))
        result["quantization"] = quantization
        if not (quantization["activation_8bit_quantize_count"] and
                quantization["compressed_int8_weight_count"] and quantization["w8a8_pattern_count"]):
            raise ValueError(f"W8A8 graph validation failed: {quantization}")
        stage = work / "publish"
        stage.mkdir(exist_ok=True)
        package = stage / f"{source.stem}.mlpackage"
        if package.exists():
            shutil.rmtree(package)
        quantized.save(str(package))
        event(f"{source.name}: compiling Core ML bundle")
        compiled = stage / f"{source.stem}.mlmodelc"
        if compiled.exists():
            shutil.rmtree(compiled)
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(stage)], check=True)
        compiled_model = ct.models.CompiledMLModel(str(compiled),
                                                 compute_units=ct.ComputeUnit.CPU_AND_NE)
        actual = compiled_model.predict({input_name: example})[output_name]
        result["quantized_sample_comparison"] = comparison(actual, float_output)
        result["compute_plan"] = compute_plan_report(compiled)
        result["compiled_model"] = compiled.name
        result["package"] = package.name
        result["artifact_sha256"] = {"compiled_model": bundle_sha256(compiled),
                                     "package": bundle_sha256(package),
                                     "float_package": bundle_sha256(float_path)}
        replace_bundle(package, output_dir / package.name)
        replace_bundle(compiled, output_dir / compiled.name)
        result["status"] = "success"
        event(f"{source.name}: SUCCESS, W8A8 patterns={quantization.get('w8a8_pattern_count')}, "
              f"ANE preferred ops={result['compute_plan'].get('ane_preferred_operation_count')}")
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        traceback.print_exc()
    result["elapsed_seconds"] = time.monotonic() - started
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json(result_path, result)
    # All reference packages are saved outside this owned temp directory.
    shutil.rmtree(temporary_root, ignore_errors=True)
    return 0 if result["status"] == "success" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("classification", "object-detection", "all"), default="all")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--models", nargs="+", help="ONNX stem/name glob filters")
    parser.add_argument("--output-dir", type=Path, help="Override output for a single task")
    parser.add_argument("--calibration-samples", type=int, default=0, help="0: all images (default)")
    parser.add_argument("--calibration-op-group-size", type=int, default=64,
                        help="Intermediate outputs per calibration group (default: 64)")
    parser.add_argument("--activation-mode", choices=("linear", "linear_symmetric"), default="linear",
                        help="Signed INT8 activation quantization (default: asymmetric linear)")
    parser.add_argument("--reference-samples", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model-timeout", type=int, default=7200, help="Per-model seconds; 0 disables")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_request:
        return worker(args.worker_request)
    args.root = args.root.resolve()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Compilation and activation calibration require Apple Silicon macOS")
    if args.calibration_samples < 0 or args.reference_samples < 0 or args.threads < 1:
        parser.error("Sample counts must be non-negative and threads must be positive")
    if args.calibration_op_group_size < 1 or args.model_timeout < 0:
        parser.error("Group size must be positive; timeout must be non-negative")
    if args.output_dir and args.task == "all":
        parser.error("--output-dir requires one task")
    subprocess.run(["xcrun", "--find", "coremlcompiler"], check=True, stdout=subprocess.DEVNULL)
    versions = tool_versions()
    script_hashes = pipeline_hashes()
    tasks = ("classification", "object-detection") if args.task == "all" else (args.task,)
    failures = 0
    selected_count = 0
    for task in tasks:
        profile = get_profile(task, args.root)
        if args.output_dir:
            profile = replace(profile, output_dir=args.output_dir.resolve())
        sources = sorted(profile.model_dir.glob("*.onnx"))
        if args.models:
            sources = [p for p in sources if any(fnmatch.fnmatch(p.name, pattern) or
                        fnmatch.fnmatch(p.stem, pattern) for pattern in args.models)]
        if not sources:
            event(f"{task}: no matching ONNX models")
            continue
        selected_count += len(sources)
        if args.inventory_only:
            event(f"{task}: {len(sources)} ONNX models, {len(image_paths(profile.calibration_dir))} calibration images")
            for source in sources:
                print(source.name)
            continue
        profile.output_dir.mkdir(parents=True, exist_ok=True)
        paths = image_paths(profile.calibration_dir)
        if args.calibration_samples:
            paths = paths[:args.calibration_samples]
        if not paths:
            raise ValueError(f"No calibration images in {profile.calibration_dir}")
        calibration_hash = calibration_fingerprint(profile)
        settings = dict(task=task, versions=versions, scripts=script_hashes,
                        preprocessing=profile.preprocessing, calibration_sha256=calibration_hash,
                        calibration_samples=len(paths), reference_samples=args.reference_samples,
                        calibration_op_group_size=args.calibration_op_group_size,
                        activation_mode=args.activation_mode)
        cache_key = hashlib.sha256(json.dumps({"data": calibration_hash,
            "preprocessing": profile.preprocessing,
            "preprocessor_source": script_hashes["coreml_task_profiles.py"]}, sort_keys=True).encode()).hexdigest()
        cache = prepare_cache(profile, paths, cache_key, args.root)
        manifest_path = profile.output_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        manifest.update(schema_version=SCHEMA_VERSION, task=task, tools=versions)
        manifest.setdefault("models", {})
        for number, source in enumerate(sources, 1):
            source_hash = sha256(source)
            settings["scripts"] = pipeline_hashes()
            fingerprint = model_fingerprint(settings, source_hash)
            old = manifest["models"].get(source.stem, {})
            if args.resume and old.get("status") == "success" and old.get("fingerprint") == fingerprint and all(
                (profile.output_dir / old.get(key, "__missing__")).is_dir() and
                old.get("artifact_sha256", {}).get(key) == bundle_sha256(profile.output_dir / old[key])
                for key in ("compiled_model", "package", "float_package")):
                event(f"{task} [{number}/{len(sources)}] {source.name}: verified fingerprint, skipping")
                continue
            work = profile.output_dir / ".work" / source.stem
            work.mkdir(parents=True, exist_ok=True)
            log = profile.output_dir / "logs" / f"{source.stem}.log"
            log.parent.mkdir(exist_ok=True)
            entry = dict(source=str(source.relative_to(args.root)), source_sha256=source_hash,
                         fingerprint=fingerprint, calibration_samples=len(paths),
                         calibration_sha256=calibration_hash, preprocessing=profile.preprocessing,
                         status="running", log=str(log.relative_to(profile.output_dir)))
            manifest["models"][source.stem] = entry
            atomic_json(manifest_path, manifest)
            request = dict(root=str(args.root.resolve()), task=task, source=str(source.resolve()),
                           output_dir=str(profile.output_dir), calibration_cache=str(cache.resolve()),
                           threads=args.threads, reference_samples=args.reference_samples,
                           calibration_op_group_size=args.calibration_op_group_size,
                           activation_mode=args.activation_mode, entry=entry)
            request_path = work / "request.json"
            atomic_json(request_path, request)
            event(f"{task} [{number}/{len(sources)}] {source.name}: starting, log={log}")
            environment = {**os.environ, "PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1",
                           "OMP_NUM_THREADS": str(args.threads), "VECLIB_MAXIMUM_THREADS": str(args.threads)}
            try:
                with log.open("w") as stream:
                    completed = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                        "--worker-request", str(request_path)], stdout=stream, stderr=subprocess.STDOUT,
                        env=environment, timeout=args.model_timeout or None)
                result = json.loads((work / "result.json").read_text())
                if completed.returncode and result.get("status") == "success":
                    result.update(status="failed", error=f"Worker exit {completed.returncode}")
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    raise
                result = {**entry, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            manifest["models"][source.stem] = result
            manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(manifest_path, manifest)
            if result["status"] != "success":
                failures += 1
            event(f"{task} [{number}/{len(sources)}] {source.name}: {result['status']} "
                  f"{result.get('error', '')}")
        report = {"schema_version": SCHEMA_VERSION, "task": task,
                  "models": manifest["models"], "updated_at": manifest.get("updated_at"),
                  "success_count": sum(m.get("status") == "success" for m in manifest["models"].values()),
                  "failed_count": sum(m.get("status") == "failed" for m in manifest["models"].values())}
        atomic_json(profile.output_dir / "conversion_report.json", report)
    if not selected_count:
        parser.error("No ONNX models selected")
    event(f"Selected {selected_count} models; failures this run: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
