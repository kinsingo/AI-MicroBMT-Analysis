#!/usr/bin/env python3
"""Compare original ONNX, float Core ML, and W8A8 in Python.

Evaluation uses held-out benchmark images; calibration images are never used as
accuracy samples. Detection agreement is not ground-truth mAP.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from coreml_task_profiles import get_profile, image_paths, load_labels, preprocess_image


VALIDATOR_VERSION = 1


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def bundle_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for filename in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(filename.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256(filename).encode("ascii"))
    return digest.hexdigest()


@dataclass
class ErrorMetrics:
    count: int = 0
    absolute_sum: float = 0.0
    square_sum: float = 0.0
    maximum: float = 0.0

    def update(self, reference: np.ndarray, candidate: np.ndarray) -> None:
        if reference.shape != candidate.shape:
            raise ValueError(f"Output shape mismatch: {reference.shape} vs {candidate.shape}")
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError("Output contains NaN or Inf")
        difference = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
        self.count += difference.size
        self.absolute_sum += float(difference.sum())
        self.square_sum += float(np.square(difference).sum())
        self.maximum = max(self.maximum, float(difference.max(initial=0)))

    def summary(self) -> dict:
        return {"elements": self.count, "max_abs_error": self.maximum,
                "mean_abs_error": self.absolute_sum / self.count if self.count else None,
                "rmse": (self.square_sum / self.count) ** 0.5 if self.count else None}


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]))
    intersection = intersection[:, 0] * intersection[:, 1]
    area = np.maximum(0, box[2] - box[0]) * np.maximum(0, box[3] - box[1])
    other = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return intersection / np.maximum(area + other - intersection, 1e-12)


def decode_detections(output: np.ndarray, confidence: float = 0.25,
                      nms_iou: float = 0.45, max_detections: int = 300) -> np.ndarray:
    """Return Nx6 (xyxy, confidence, zero-based COCO class), in 640-pixel space.

    These independent comparison settings are explicit and do not claim to be
    the proprietary GUI decoder. YOLOv10's top-K output is already xyxy/score/class
    and keeps its original NMS-free contract.
    """
    if output.ndim != 3 or output.shape[0] != 1:
        raise ValueError(f"Unsupported detection output shape: {output.shape}")
    if not np.isfinite(output).all():
        raise ValueError("Detection output contains NaN or Inf")
    if output.shape[1:] == (300, 6):
        rows = output[0].copy()
        mask = ((rows[:, 4] >= confidence) & (rows[:, 5] >= 0) & (rows[:, 5] < 80)
                & (rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1]))
        rows = rows[mask]
        return rows[np.argsort(-rows[:, 4], kind="stable")[:max_detections]]
    if output.shape[1:] == (84, 8400):
        raw = output[0].T
        classes = raw[:, 4:].argmax(axis=1)
        scores = raw[np.arange(raw.shape[0]), classes + 4]
    elif output.shape[1:] == (25200, 85):
        raw = output[0]
        classes = raw[:, 5:].argmax(axis=1)
        scores = raw[np.arange(raw.shape[0]), classes + 5] * raw[:, 4]
    else:
        raise ValueError(f"Unsupported detection output shape: {output.shape}")
    keep = np.flatnonzero((scores >= confidence) & (raw[:, 2] > 0) & (raw[:, 3] > 0))
    raw = raw[keep]
    boxes = np.column_stack((raw[:, :2] - raw[:, 2:4] / 2, raw[:, :2] + raw[:, 2:4] / 2))
    detections = np.column_stack((boxes, scores[keep], classes[keep])).astype(np.float32)
    order = np.argsort(-detections[:, 4], kind="stable")
    selected = []
    while order.size and len(selected) < max_detections:
        index = int(order[0])
        selected.append(index)
        remaining = order[1:]
        if not remaining.size:
            break
        same_class = detections[remaining, 5] == detections[index, 5]
        suppressed = same_class & (box_iou(detections[index, :4], detections[remaining, :4]) > nms_iou)
        order = remaining[~suppressed]
    return detections[selected] if selected else np.empty((0, 6), dtype=np.float32)


@dataclass
class DetectionAgreement:
    reference_count: int = 0
    candidate_count: int = 0
    matched: int = 0
    iou_sum: float = 0.0
    score_absolute_sum: float = 0.0
    box_absolute_sum: float = 0.0

    def update(self, reference: np.ndarray, candidate: np.ndarray, threshold: float = 0.5) -> None:
        self.reference_count += len(reference)
        self.candidate_count += len(candidate)
        edges = []
        for index, row in enumerate(reference):
            same = np.flatnonzero(candidate[:, 5] == row[5])
            overlaps = box_iou(row[:4], candidate[same, :4])
            edges.extend((float(iou), index, int(other)) for other, iou in zip(same, overlaps)
                         if iou >= threshold)
        used_reference, used_candidate = set(), set()
        # Highest-IoU one-to-one matching is insensitive to top-K row reordering.
        for iou, first, second in sorted(edges, reverse=True):
            if first in used_reference or second in used_candidate:
                continue
            used_reference.add(first)
            used_candidate.add(second)
            self.matched += 1
            self.iou_sum += iou
            self.score_absolute_sum += float(abs(reference[first, 4] - candidate[second, 4]))
            self.box_absolute_sum += float(np.abs(reference[first, :4] - candidate[second, :4]).sum())

    def summary(self) -> dict:
        return {"reference_detections": self.reference_count, "w8a8_detections": self.candidate_count,
                "matched_same_class_iou_ge_0_5": self.matched,
                "reference_matched_fraction": self.matched / self.reference_count if self.reference_count else None,
                "w8a8_matched_fraction": self.matched / self.candidate_count if self.candidate_count else None,
                "mean_matched_iou": self.iou_sum / self.matched if self.matched else None,
                "mean_matched_score_abs_change": self.score_absolute_sum / self.matched if self.matched else None,
                "mean_matched_coordinate_abs_change_pixels": self.box_absolute_sum / (4 * self.matched) if self.matched else None}


def semantic_fields(output: np.ndarray) -> dict[str, np.ndarray]:
    if output.shape[1:] == (84, 8400):
        return {"coordinates_xywh": output[:, :4], "class_scores": output[:, 4:]}
    if output.shape[1:] == (25200, 85):
        return {"coordinates_xywh": output[..., :4], "objectness": output[..., 4], "class_scores": output[..., 5:]}
    if output.shape[1:] == (300, 6):
        return {"coordinates_xyxy_ranked_rows": output[..., :4], "scores_ranked_rows": output[..., 4],
                "class_indices_ranked_rows": output[..., 5]}
    raise ValueError(f"Unknown detection output: {output.shape}")


def dataset_audit(profile, paths: list[Path]) -> tuple[dict, str]:
    """Detect calibration/evaluation content overlap, even with renamed files."""
    calibration = image_paths(profile.calibration_dir)
    calibration_hashes = {sha256(p) for p in calibration}
    evaluation_hashes = [sha256(p) for p in paths]
    overlap = [str(p) for p, digest in zip(paths, evaluation_hashes) if digest in calibration_hashes]
    fingerprint = hashlib.sha256()
    for path, digest in zip(paths, evaluation_hashes):
        fingerprint.update(str(path.relative_to(profile.evaluation_dir)).encode() + b"\0" + digest.encode())
    audit = {"calibration_images": len(calibration), "evaluation_images_selected": len(paths),
             "calibration_evaluation_content_overlap_count": len(overlap), "overlap_examples": overlap[:10],
             "evaluation_content_sha256": fingerprint.hexdigest()}
    if overlap:
        raise ValueError(f"Calibration/evaluation content overlaps in {len(overlap)} images: {overlap[:3]}")
    return audit, fingerprint.hexdigest()


def predict(model, input_name: str, output_name: str, tensor: np.ndarray, shape: tuple) -> np.ndarray:
    outputs = model.predict({input_name: tensor})
    return checked_output(outputs, output_name, shape)


def checked_output(outputs, output_name: str, shape: tuple) -> np.ndarray:
    if output_name not in outputs:
        raise ValueError(f"Expected output {output_name!r}, found {list(outputs)}")
    output = np.asarray(outputs[output_name])
    if output.dtype != np.float32:
        raise ValueError(f"Expected FP32 external output, found {output.dtype}")
    if output.shape != shape:
        raise ValueError(f"Expected output shape {shape}, found {output.shape}")
    if not np.isfinite(output).all():
        raise ValueError("Model output contains NaN or Inf")
    return output


def prediction_batches(paths, completed, profile, float_model, quantized_model, entry, batch_size):
    """Batch independent feature dictionaries, keeping model tensor batch=1."""
    shape = tuple(entry["output_shape"])
    input_name, output_name = entry["input_name"], entry["output_name"]
    for start in range(completed, len(paths), batch_size):
        tensors = [preprocess_image(path, profile) for path in paths[start:start + batch_size]]
        if len(tensors) == 1:
            original = [predict(float_model, input_name, output_name, tensors[0], shape)]
            quantized = [predict(quantized_model, input_name, output_name, tensors[0], shape)]
        else:
            features = [{input_name: tensor} for tensor in tensors]
            first, second = float_model.predict(features), quantized_model.predict(features)
            if len(first) != len(tensors) or len(second) != len(tensors):
                raise ValueError("Core ML feature-batch prediction count mismatch")
            original = [checked_output(value, output_name, shape) for value in first]
            quantized = [checked_output(value, output_name, shape) for value in second]
        for offset, (tensor, first, second) in enumerate(zip(tensors, original, quantized)):
            yield start + offset, tensor, first, second


def resolve_artifact(profile, filename: str) -> Path:
    path = Path(filename)
    return path if path.is_absolute() else profile.output_dir / path


def validate_model(profile, stem, entry, paths, labels, dataset_hash, args) -> dict:
    import coremltools as ct

    source = profile.model_dir / f"{stem}.onnx"
    source_hash = sha256(source)
    if source_hash != entry["source_sha256"]:
        raise ValueError("Source ONNX changed since compilation; recompile first")
    if tuple(entry["input_shape"]) != profile.input_shape:
        raise ValueError(f"Manifest input shape does not match task: {entry['input_shape']}")
    output_shape = tuple(entry["output_shape"])
    if profile.task == "classification" and output_shape != (1, 1000):
        raise ValueError(f"Invalid classification output: {output_shape}")
    fingerprint = hashlib.sha256(json.dumps({"version": VALIDATOR_VERSION, "entry": entry,
        "dataset_hash": dataset_hash, "labels": {str(p): label for p, label in labels.items()},
        "validator_sources": {name: sha256(Path(__file__).with_name(name)) for name in
            ("validate_coreml.py", "coreml_task_profiles.py", "onnx_reference.py")},
        "reference_samples": args.reference_samples,
        "reference_compute_units": args.reference_compute_units, "confidence": args.confidence,
        "nms_iou": args.nms_iou,
        "prediction_batch_size": args.prediction_batch_size}, sort_keys=True).encode()).hexdigest()
    checkpoint_path = profile.output_dir / ".validation" / f"{stem}.json"
    state = {}
    if args.resume and checkpoint_path.is_file():
        saved = json.loads(checkpoint_path.read_text())
        if saved.get("fingerprint") == fingerprint:
            state = saved
    completed = state.get("completed_images", 0)
    errors = ErrorMetrics(**state.get("errors", {}))
    reference_errors = ErrorMetrics(**state.get("reference_errors", {}))
    onnx_w8a8_errors = ErrorMetrics(**state.get("onnx_w8a8_errors", {}))
    agreement = DetectionAgreement(**state.get("agreement", {}))
    fields = {name: ErrorMetrics(**value) for name, value in state.get("fields", {}).items()}
    counters = state.get("counters", {"float_top1": 0, "float_top5": 0, "w8a8_top1": 0,
        "w8a8_top5": 0, "top1_agreement": 0, "onnx_float_top1_agreement": 0,
        "reference_samples": 0})
    float_path = resolve_artifact(profile, entry.get("float_package", f".work/{stem}/float.mlpackage"))
    compiled_path = resolve_artifact(profile, entry["compiled_model"])
    for path in (float_path, compiled_path):
        if not path.is_dir():
            raise FileNotFoundError(f"Required model artifact is missing: {path}")
    artifact_hashes = entry.get("artifact_sha256", {})
    if artifact_hashes:
        for name, path in (("float_package", float_path), ("compiled_model", compiled_path)):
            if bundle_sha256(path) != artifact_hashes.get(name):
                raise ValueError(f"{name} bundle changed after compilation; recompile first: {path}")
    reference_units = (ct.ComputeUnit.CPU_ONLY if args.reference_compute_units == "cpu"
                       else ct.ComputeUnit.CPU_AND_GPU)
    float_model = ct.models.MLModel(str(float_path), compute_units=reference_units)
    quantized_model = ct.models.CompiledMLModel(str(compiled_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    reference_model = None
    if completed < min(len(paths), args.reference_samples):
        import onnx
        from onnx_reference import make_reference_evaluator
        reference_model = make_reference_evaluator(onnx.load(str(source)))
    started = time.monotonic()

    def checkpoint():
        atomic_json(checkpoint_path, {"fingerprint": fingerprint, "completed_images": completed,
            "errors": asdict(errors), "reference_errors": asdict(reference_errors),
            "onnx_w8a8_errors": asdict(onnx_w8a8_errors), "agreement": asdict(agreement),
            "fields": {name: asdict(value) for name, value in fields.items()}, "counters": counters})

    for index, tensor, original, quantized in prediction_batches(
            paths, completed, profile, float_model, quantized_model, entry, args.prediction_batch_size):
        errors.update(original, quantized)
        if index < args.reference_samples:
            expected = np.asarray(reference_model.run([entry["output_name"]], {entry["input_name"]: tensor})[0], dtype=np.float32)
            reference_errors.update(expected, original)
            onnx_w8a8_errors.update(expected, quantized)
            counters["reference_samples"] += 1
            if profile.task == "classification":
                counters["onnx_float_top1_agreement"] += int(expected.argmax() == original.argmax())
        if profile.task == "classification":
            label = labels[paths[index]]
            float_ranks = np.argsort(-original[0], kind="stable")[:5]
            w8_ranks = np.argsort(-quantized[0], kind="stable")[:5]
            for key, ranks in (("float", float_ranks), ("w8a8", w8_ranks)):
                counters[key + "_top1"] += int(ranks[0] == label)
                counters[key + "_top5"] += int(label in ranks)
            counters["top1_agreement"] += int(float_ranks[0] == w8_ranks[0])
        else:
            first_fields, second_fields = semantic_fields(original), semantic_fields(quantized)
            for name in first_fields:
                fields.setdefault(name, ErrorMetrics()).update(first_fields[name], second_fields[name])
            agreement.update(decode_detections(original, args.confidence, args.nms_iou),
                             decode_detections(quantized, args.confidence, args.nms_iou))
        completed = index + 1
        if completed % args.checkpoint_every == 0 or completed == len(paths):
            checkpoint()
            print(f"[{profile.task}] {stem}: {completed}/{len(paths)} evaluation images", flush=True)
    result = {"status": "success", "source_sha256": source_hash, "evaluation_images": completed,
        "conversion_fingerprint": entry["fingerprint"],
        "compiled_artifact_sha256": entry["artifact_sha256"]["compiled_model"],
        "float_reference_sha256": entry["artifact_sha256"]["float_package"],
        "evaluation_content_sha256": dataset_hash, "validation_fingerprint": fingerprint,
        "evaluation_split": "Evaluation_Dataset", "test_split_used": False,
        "compute_units": "CPU_AND_NE", "float_coreml_reference": str(float_path),
        "reference_compute_units": "CPU_ONLY" if args.reference_compute_units == "cpu" else "CPU_AND_GPU",
        "quantized_compute_units": "CPU_AND_NE",
        "compiled_w8a8_model": str(compiled_path), "output_error_float_vs_w8a8": errors.summary(),
        "onnx_reference_samples": counters["reference_samples"],
        "output_error_onnx_vs_float": reference_errors.summary(),
        "output_error_onnx_vs_w8a8": onnx_w8a8_errors.summary(),
        "native_runner": {"status": "not_requested"},
        "elapsed_this_run_seconds": time.monotonic() - started,
        "accuracy_acceptance_threshold": None, "quantization": entry.get("quantization", {}),
        "reference_and_compiled_artifact_hashes_verified": bool(artifact_hashes),
        "compute_plan": entry.get("compute_plan", {}),
        "prediction_batch_size": args.prediction_batch_size,
        "prediction_batch_semantics": "independent feature dictionaries; model tensor batch remains 1"}
    if profile.task == "classification":
        result["classification"] = {key: counters[key] / completed for key in
            ("float_top1", "float_top5", "w8a8_top1", "w8a8_top5", "top1_agreement")}
        result["classification"].update(
            top1_drop_percentage_points=100 * (counters["float_top1"] - counters["w8a8_top1"]) / completed,
            top5_drop_percentage_points=100 * (counters["float_top5"] - counters["w8a8_top5"]) / completed,
            onnx_float_top1_agreement=counters["onnx_float_top1_agreement"] / counters["reference_samples"] if counters["reference_samples"] else None)
    else:
        result["detection"] = {"output_agreement": agreement.summary(),
            "raw_semantic_errors": {name: value.summary() for name, value in fields.items()},
            "comparison_postprocessing": {"confidence_threshold": args.confidence, "class_aware_nms_iou": args.nms_iou,
                "max_detections": 300, "match_iou": 0.5, "coordinate_space": "640x640 input pixels",
                "yolov10_nms": False, "gui_decoder_equivalence_verified": False},
            "map": {"status": "unavailable", "reason": "No ground-truth annotations and image-coordinate mapping supplied; output agreement is not mAP."}}
    return result


def worker(request_path: Path) -> int:
    """Keep native Core ML compiler/model state inside one short-lived process."""
    import tempfile
    request = json.loads(request_path.read_text())
    arguments = request["arguments"]
    arguments.setdefault("reference_compute_units", "cpu")
    arguments["root"] = Path(arguments["root"])
    args = argparse.Namespace(**arguments)
    profile = get_profile(request["task"], args.root)
    temporary = request_path.parent / f"{request['stem']}.tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temporary.resolve())
    tempfile.tempdir = None
    try:
        paths = image_paths(profile.evaluation_dir)
        if args.limit:
            paths = paths[:args.limit]
        labels = load_labels(profile)
        result = validate_model(profile, request["stem"], request["entry"], paths, labels,
                                request["dataset_hash"], args)
    except BaseException as exc:
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()}
        traceback.print_exc()
    atomic_json(Path(request["result_path"]), result)
    shutil.rmtree(temporary, ignore_errors=True)
    return 0 if result["status"] == "success" else 1


def isolated_validation(profile, stem, entry, dataset_hash, args) -> dict:
    directory = profile.output_dir / ".validation"
    directory.mkdir(parents=True, exist_ok=True)
    request_path = directory / f"{stem}.request.json"
    result_path = directory / f"{stem}.result.json"
    log_path = directory / f"{stem}.log"
    arguments = {name: (str(value.resolve()) if isinstance(value, Path) else value)
                 for name, value in vars(args).items() if name != "worker_request"}
    atomic_json(request_path, {"task": profile.task, "stem": stem, "entry": entry,
        "dataset_hash": dataset_hash, "arguments": arguments, "result_path": str(result_path)})
    result_path.unlink(missing_ok=True)
    print(f"[{profile.task}] {stem}: validating in isolated worker; log={log_path}", flush=True)
    with log_path.open("w") as stream:
        completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--task", profile.task,
            "--worker-request", str(request_path)], stdout=stream, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"}, timeout=args.model_timeout or None)
    if not result_path.is_file():
        raise RuntimeError(f"Validation worker exit {completed.returncode} without result; see {log_path}")
    result = json.loads(result_path.read_text())
    result["log"] = str(log_path.relative_to(profile.output_dir))
    if completed.returncode and result.get("status") == "success":
        result.update(status="failed", error=f"Validation worker exit {completed.returncode}; see {log_path}")
    return result


def validate_task(task: str, args) -> bool:
    profile = get_profile(task, args.root)
    manifest_path = profile.output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No compiled-model manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1 or manifest.get("task") != task:
        raise ValueError(f"Invalid manifest schema/task: {manifest_path}")
    paths = image_paths(profile.evaluation_dir)
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No evaluation images: {profile.evaluation_dir}")
    labels = load_labels(profile)
    audit, dataset_hash = dataset_audit(profile, paths)
    models = manifest.get("models", {})
    selected = {stem: entry for stem, entry in sorted(models.items())
                if not args.models or any(fnmatch.fnmatch(stem, pattern) for pattern in args.models)}
    if not selected:
        raise ValueError(f"No models matched in {manifest_path}")
    report_path = profile.output_dir / "validation_report.json"
    report = {"schema_version": 1, "validator_version": VALIDATOR_VERSION, "task": task,
        "created_utc": datetime.now(timezone.utc).isoformat(), "dataset_audit": audit,
        "reference_compute_units_option": args.reference_compute_units,
        "quantized_compute_units": "CPU_AND_NE",
        "evaluation_limit": args.limit, "models": {}}
    if args.resume and report_path.is_file():
        previous = json.loads(report_path.read_text())
        if previous.get("task") == task:
            # Keep results for models outside a filtered run, clearly tagged with
            # their own evaluation sample count, source hash, and timestamp.
            report["models"].update(previous.get("models", {}))
    failures = 0
    for stem, entry in selected.items():
        try:
            if entry.get("status") != "success":
                raise ValueError(f"Compilation status is {entry.get('status')!r}; no valid W8A8 artifact")
            result = isolated_validation(profile, stem, entry, dataset_hash, args)
            if result["status"] != "success":
                failures += 1
        except Exception as exc:
            failures += 1
            result = {"status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
            print(f"[{task}] {stem}: FAILED: {exc}", file=sys.stderr, flush=True)
        result["validated_utc"] = datetime.now(timezone.utc).isoformat()
        report["models"][stem] = result
        report["selected_models"] = len(selected)
        report["selected_failures"] = failures
        atomic_json(report_path, report)
    return failures == 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("classification", "object-detection", "all"), required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--limit", type=int, help="Use first N held-out evaluation images (default: all)")
    parser.add_argument("--models", nargs="+", help="Model-stem glob patterns")
    parser.add_argument("--reference-samples", type=int, default=1,
                        help="First N evaluation images also run original ONNX ReferenceEvaluator (default: 1)")
    parser.add_argument("--reference-compute-units", choices=("cpu", "cpu-gpu"), default="cpu",
                        help="Offline float reference backend only; W8A8 stays CPU+ANE (default: cpu)")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--prediction-batch-size", type=int, default=16,
                        help="Batch independent Core ML predictions, retaining model batch=1 (default: 16)")
    parser.add_argument("--model-timeout", type=int, default=7200,
                        help="Per-model validation worker timeout in seconds; 0 disables (default: 7200)")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_request:
        return worker(args.worker_request)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.reference_samples < 0 or args.checkpoint_every <= 0 or args.prediction_batch_size <= 0:
        parser.error("--reference-samples must be nonnegative; checkpoint and prediction batch sizes positive")
    if not 0 <= args.confidence <= 1 or not 0 <= args.nms_iou <= 1:
        parser.error("confidence and NMS IoU must be in [0,1]")
    if args.model_timeout < 0:
        parser.error("--model-timeout must be nonnegative")
    tasks = ("classification", "object-detection") if args.task == "all" else (args.task,)
    successful = True
    for task in tasks:
        try:
            successful = validate_task(task, args) and successful
        except Exception as exc:
            print(f"[{task}] Validation setup failed: {exc}", file=sys.stderr)
            successful = False
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
