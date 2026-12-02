"""Image preparation shared by the TensorRT calibration tools.

Imports are deliberately lazy so command help needs only Python's stdlib.
The benchmark receives already prepared 224x224 images. This module does not
invent an upstream crop recipe for calibration images.
"""

import hashlib
from pathlib import Path


PREPROCESS_ID = "onnx_references_prepared224_rgb_imagenet_nchw_v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocess_description(resolution):
    return {
        "id": PREPROCESS_ID,
        "source_size": [224, 224],
        "source_policy": "require_already_prepared_224x224; no implicit crop",
        "decode": "OpenCV IMREAD_COLOR (BGR), then COLOR_BGR2RGB",
        "resize": "none at 224; OpenCV INTER_LINEAR otherwise",
        "target_size": [resolution, resolution],
        "scale": "float32 / 255",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "layout": "NCHW",
        "dtype": "float32",
        "cache_shape": [1, 3, resolution, resolution],
    }


def preprocess_image(path, resolution):
    """Return contiguous float32 [1,3,H,W], matching the reference adapter."""
    import cv2
    import numpy as np

    if resolution <= 0:
        raise ValueError("resolution must be positive")
    # imdecode also handles non-ASCII Windows paths consistently.
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode image: {}".format(path))
    if image.shape != (224, 224, 3):
        raise ValueError(
            "Expected an already prepared 224x224 image, got {}: {}. "
            "Apply the benchmark's verified upstream crop to the calibration "
            "split first; no arbitrary crop/resize is substituted.".format(image.shape, path)
        )
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if resolution != 224:
        image = cv2.resize(image, (resolution, resolution), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) * np.float32(1.0 / 255.0)
    image = (image - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)) / np.asarray(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    output = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite preprocessed input: {}".format(path))
    return output
