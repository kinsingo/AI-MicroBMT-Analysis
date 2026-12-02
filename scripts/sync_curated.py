"""Refresh the compact release inputs from the authors' curated task folders."""
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT.parent
TASKS = {"classification": "Classification", "detection": "ObjectDetection"}


def read_export(path, task, scenario):
    fixed = scenario == "Multi-Stream"
    quality = "accuracy" if task == "classification" else ("mAP_50" if fixed else "mAP50")
    timing = "sample_latency_average" if scenario == "Single-Stream" else "samples_per_second"
    columns = ["task", "scenario"]
    if fixed:
        columns.append("query_samples")
    columns.extend([quality, timing, "accelerator_type", "benchmark_model"])
    task_label = "Image Classification" if task == "classification" else "Object Detection"
    content = path.read_bytes()
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != columns:
        raise ValueError(f"Unexpected measurement columns in {path}")
    count = 0
    for row in reader:
        if len(row) != len(columns) or row[:2] != [task_label, scenario]:
            raise ValueError(f"Unexpected measurement row {reader.line_num} in {path}")
        count += 1
    if not count:
        raise ValueError(f"No measurements in {path}")
    return content, columns, count


def main():
    entries = []
    contents = {}
    for task, source_task in TASKS.items():
        source = PREP / f"JPDC-Preparation-Analysis-{source_task}"
        files = sorted(source.glob("* variant/* results.csv"))
        fixed = ("multistream variant/multi-stream.csv" if task == "classification"
                 else "yolov5_8_11_multistream/objectDetection_multistream.csv")
        files.append(source / fixed)
        for path in files:
            if path == source / fixed:
                scenario = "Multi-Stream"
                public = ROOT / "data" / task / "fixed_n/multi_stream.csv"
            else:
                family = path.parent.name.removesuffix(" variant").replace(" ", "_")
                scenario = "Single-Stream" if "single-stream" in path.name else "Offline"
                suffix = scenario.lower().replace("-", "_")
                public = ROOT / "data" / task / "base" / f"{family}_{suffix}.csv"
            content, columns, count = read_export(path, task, scenario)
            if public in contents:
                raise ValueError(f"Duplicate public measurement path: {public}")
            contents[public] = content
            entries.append({
                "source_path": path.relative_to(PREP).as_posix(),
                "public_path": public.relative_to(ROOT).as_posix(),
                "scenario": scenario, "row_count": count,
                "columns": json.dumps(columns),
                "sha256": hashlib.sha256(content).hexdigest(),
            })
    if len(entries) != 36 or sum(row["row_count"] for row in entries) != 1591:
        raise ValueError("Unexpected curated campaign size")
    for public, content in contents.items():
        if not public.is_file() or public.read_bytes() != content:
            public.parent.mkdir(parents=True, exist_ok=True)
            public.write_bytes(content)
    with (ROOT / "data/manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


if __name__ == "__main__":
    main()
