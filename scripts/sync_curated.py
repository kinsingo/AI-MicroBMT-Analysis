"""Refresh the compact release inputs from the authors' curated task folders."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT.parent
TASKS = {"classification": "Classification", "detection": "ObjectDetection"}


def main():
    entries = []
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
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                if not rows or any(row["scenario"] != scenario for row in rows):
                    raise ValueError(f"Unexpected scenario in {path}")
            public.parent.mkdir(parents=True, exist_ok=True)
            if not public.is_file() or path.read_bytes() != public.read_bytes():
                shutil.copyfile(path, public)
            entries.append({
                "source_path": path.relative_to(PREP).as_posix(),
                "public_path": public.relative_to(ROOT).as_posix(),
                "scenario": scenario, "row_count": len(rows),
                "columns": json.dumps(reader.fieldnames),
                "sha256": hashlib.sha256(public.read_bytes()).hexdigest(),
            })
    if len(entries) != 36 or sum(row["row_count"] for row in entries) != 1591:
        raise ValueError("Unexpected curated campaign size")
    with (ROOT / "data/manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


if __name__ == "__main__":
    main()
