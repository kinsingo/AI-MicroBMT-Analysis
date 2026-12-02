"""Shared dataset and tensor contracts for the two Core ML benchmark tasks."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class TaskProfile:
    task: str
    model_dir: Path
    calibration_dir: Path
    evaluation_dir: Path
    test_dir: Path
    output_dir: Path
    input_shape: tuple[int, int, int, int]

    @property
    def preprocessing(self) -> dict:
        result = {"color": "RGB", "layout": "NCHW", "dtype": "float32",
                  "scale": 1.0 / 255.0, "resize": "none", "input_shape": list(self.input_shape)}
        if self.task == "classification":
            result.update(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return result


def get_profile(task: str, root: Path) -> TaskProfile:
    if task not in ("classification", "object-detection"):
        raise ValueError(f"Unknown task: {task!r}")
    root = Path(root).resolve()
    name = "Classification" if task == "classification" else "ObjectDetection"
    size = 224 if task == "classification" else 640
    dataset = root / "build" / "Dataset" / name
    return TaskProfile(task, root / "build" / "Model" / name,
                       dataset / "Calibration_Images", dataset / "Evaluation_Dataset",
                       dataset / "Test_Dataset", root / "build" / "Model" / f"{name}_int8_W8A8",
                       (1, 3, size, size))


def image_paths(directory: Path) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    return sorted(p.resolve() for p in directory.rglob("*")
                  if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def preprocess_image(path: Path, profile: TaskProfile) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    height, width = profile.input_shape[-2:]
    if image.shape[:2] != (height, width):
        raise ValueError(f"{path}: expected {width}x{height}, got {image.shape[1]}x{image.shape[0]}; "
                         "benchmark images must already be preprocessed")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    # Keep the operation order the same as the native OpenCV implementation.
    image *= np.float32(1.0 / 255.0)
    if profile.task == "classification":
        image -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        image /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def load_labels(profile: TaskProfile) -> dict[Path, int]:
    """Read the existing classification evaluation maps and check full coverage."""
    if profile.task != "classification":
        return {}
    paths = image_paths(profile.evaluation_dir)
    by_name: dict[str, Path] = {}
    for path in paths:
        if path.name in by_name:
            raise ValueError(f"Ambiguous duplicate image basename: {path.name}")
        by_name[path.name] = path
    labels: dict[Path, int] = {}
    maps = sorted(profile.evaluation_dir.glob("val_map_*.txt"))
    if not maps:
        raise FileNotFoundError(f"No val_map_*.txt in {profile.evaluation_dir}")
    for label_map in maps:
        for number, line in enumerate(label_map.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                filename, raw_label = line.rsplit(maxsplit=1)
                label = int(raw_label)
            except ValueError as exc:
                raise ValueError(f"Invalid label at {label_map}:{number}: {line!r}") from exc
            if not 0 <= label < 1000:
                raise ValueError(f"Class index outside [0,999] at {label_map}:{number}: {label}")
            path = by_name.get(Path(filename).name)
            if path is None:
                raise ValueError(f"Missing image for {label_map}:{number}: {filename}")
            if path in labels:
                raise ValueError(f"Duplicate label for {path} at {label_map}:{number}")
            labels[path] = label
    missing = set(paths) - labels.keys()
    if missing:
        raise ValueError(f"Missing labels for {len(missing)} evaluation images; first: {min(missing)}")
    return labels


def calibration_fingerprint(profile: TaskProfile) -> str:
    """Hash ordered relative paths and file contents, without touching the dataset."""
    digest = hashlib.sha256()
    for path in image_paths(profile.calibration_dir):
        digest.update(path.relative_to(profile.calibration_dir.resolve()).as_posix().encode())
        digest.update(b"\0")
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
