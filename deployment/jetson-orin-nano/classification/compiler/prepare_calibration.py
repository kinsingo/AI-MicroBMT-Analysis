#!/usr/bin/env python3
"""Create a deterministic real-image calibration cache, never random inputs."""

import argparse
import json
import re
import sys
from pathlib import Path


from preprocess import preprocess_description, preprocess_image, sha256_file


def read_image_list(root, image_list):
    """Preserve the explicit file order and reject duplicate/escaping paths."""
    root = Path(root).resolve()
    items, seen = [], set()
    for line_number, line in enumerate(Path(image_list).read_text(encoding="utf-8-sig").splitlines(), 1):
        relative = line.strip()
        if not relative or relative.startswith("#"):
            continue
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise ValueError("Image list line {} escapes images root".format(line_number))
        if Path(relative).is_absolute() or not candidate.is_file():
            raise ValueError("Image list line {} is not a relative existing image: {}".format(line_number, relative))
        if candidate in seen:
            raise ValueError("Duplicate image path at line {}".format(line_number))
        seen.add(candidate)
        items.append((candidate.relative_to(root).as_posix(), candidate))
    if not items:
        raise ValueError("Image list contains no images")
    return items


def reject_evaluation_dataset(*values):
    # This catches accidental use of the known benchmark test set. Provenance
    # still depends on the researcher's truthful split declaration; renaming a
    # dataset cannot establish independence. Optional hash exclusion is stronger.
    for value in values:
        normalized = re.sub(r"[^a-z0-9]", "", str(value).lower())
        if "imagenetv2" in normalized:
            raise ValueError("ImageNetV2 is the evaluation set and cannot be used for calibration")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--images-root", required=True, type=Path)
    result.add_argument("--image-list", required=True, type=Path,
                        help="UTF-8 list of relative paths, one per line, fixed representative order")
    result.add_argument("--output-dir", required=True, type=Path, help="New or empty cache directory")
    result.add_argument("--resolution", required=True, type=int)
    result.add_argument("--model-variant", required=True, help="Exact backbone/activation/training variant identity")
    result.add_argument("--dataset-name", required=True)
    result.add_argument("--dataset-split", required=True, choices=("train", "calibration"))
    result.add_argument("--preparation-description", required=True,
                        help="Actual upstream preparation/crop applied to obtain 224x224 inputs")
    result.add_argument("--selection-description", required=True,
                        help="How this fixed list represents deployment images/classes; labels are not calibration inputs")
    result.add_argument("--evaluation-images-root", type=Path,
                        help="Optional evaluation root for byte-hash overlap exclusion")
    result.add_argument("--evaluation-image-list", type=Path,
                        help="Optional complete evaluation list; use together with evaluation-images-root")
    return result


def prepare(args):
    if args.resolution <= 0:
        raise ValueError("resolution must be positive")
    if not args.model_variant.strip() or not args.preparation_description.strip() or not args.selection_description.strip():
        raise ValueError("Variant, preparation, and selection descriptions cannot be empty")
    reject_evaluation_dataset(args.dataset_name, args.images_root, args.image_list)
    selected = read_image_list(args.images_root, args.image_list)
    for relative, _ in selected:
        reject_evaluation_dataset(relative)
    if bool(args.evaluation_images_root) != bool(args.evaluation_image_list):
        raise ValueError("Supply both evaluation-images-root and evaluation-image-list")
    overlap_check = {"status": "not_checked", "limitation": "split declaration only; no evaluation byte-hash list supplied"}
    excluded_hashes = set()
    if args.evaluation_image_list:
        evaluation = read_image_list(args.evaluation_images_root, args.evaluation_image_list)
        excluded_hashes = {sha256_file(path) for _, path in evaluation}
        overlap_check = {
            "status": "byte_hash_disjoint",
            "evaluation_list_sha256": sha256_file(args.evaluation_image_list),
            "evaluation_images_count": len(evaluation),
            "limitation": "byte hashes do not detect re-encoded or transformed copies; dataset provenance is still required",
        }
    import cv2
    import numpy as np

    destination = args.output_dir.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Output directory is not empty; choose a new cache path")
    # Validate every source hash before writing any cache samples.
    records, image_hashes = [], set()
    for relative, path in selected:
        digest = sha256_file(path)
        if digest in image_hashes:
            raise ValueError("Duplicate image content in calibration list: {}".format(relative))
        if digest in excluded_hashes:
            raise ValueError("Calibration image overlaps the evaluation set: {}".format(relative))
        image_hashes.add(digest)
        records.append({"source_relative_path": relative, "source_sha256": digest})
    (destination / "samples").mkdir(parents=True, exist_ok=True)
    for index, ((_, path), record) in enumerate(zip(selected, records)):
        output = preprocess_image(path, args.resolution)
        cache_relative = "samples/{:06d}.npy".format(index)
        cache_path = destination / cache_relative
        np.save(str(cache_path), output, allow_pickle=False)
        record.update({"cache_relative_path": cache_relative, "cache_sha256": sha256_file(cache_path)})
    manifest = {
        "schema": "aibmt.calibration-cache.v1",
        "model_variant": args.model_variant,
        "resolution": args.resolution,
        "dataset": {"name": args.dataset_name, "split": args.dataset_split,
                    "images_root": str(args.images_root.resolve()),
                    "preparation_description": args.preparation_description,
                    "selection_description": args.selection_description},
        "image_list_sha256": sha256_file(args.image_list),
        "image_count": len(records),
        "preprocessing": preprocess_description(args.resolution),
        "evaluation_overlap_check": overlap_check,
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__},
        "implementation_sha256": {
            "prepare_calibration.py": sha256_file(__file__),
            "common/preprocess.py": sha256_file(Path(__file__).resolve().parents[1] / "common" / "preprocess.py"),
        },
        "samples": records,
    }
    manifest_path = destination / "calibration_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Prepared {} actual images: {}".format(len(records), manifest_path))
    print("SHA256: {}".format(sha256_file(manifest_path)))
    return manifest_path


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        prepare(args)
    except (ImportError, OSError, ValueError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Release copy prepared by the AI-MicroBMT authors. Source fingerprint and changes are described in deployment/source_manifest.csv and deployment/README.md.
