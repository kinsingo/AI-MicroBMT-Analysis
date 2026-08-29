"""Input-integrity and public-release safety checks."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path


class ValidationError(RuntimeError):
    """Raised when the public artifact contract is violated."""


EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
ABSOLUTE_PATH_RE = re.compile(
    r"(?:/" + r"Users/[^/\s]+|/" + r"home/[^/\s]+|[A-Za-z]:\\" + r"Users\\[^\\\s]+)"
)
SECRET_RE = re.compile(
    r"(?:api[_-]?key|secret[_-]?key|access[_-]?token|private[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}",
    re.IGNORECASE,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _csv_contract(path: Path) -> tuple[int, list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValidationError(f"Empty CSV: {path}") from exc
        rows = list(reader)
    return len(rows), header


def validate_data_manifest(repo_root: Path) -> dict[str, object]:
    manifest_path = repo_root / "data" / "manifest.csv"
    if not manifest_path.is_file():
        raise ValidationError(f"Missing data manifest: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        entries = list(csv.DictReader(handle))
    if len(entries) != 38:
        raise ValidationError(f"Expected 38 measurement inputs, found {len(entries)}")

    seen: set[str] = set()
    total_rows = 0
    total_bytes = 0
    for entry in entries:
        relative = entry["public_path"]
        if relative in seen:
            raise ValidationError(f"Duplicate manifest public_path: {relative}")
        seen.add(relative)
        path = (repo_root / relative).resolve()
        try:
            path.relative_to(repo_root.resolve())
        except ValueError as exc:
            raise ValidationError(f"Manifest path escapes repository: {relative}") from exc
        if not path.is_file():
            raise ValidationError(f"Missing manifest input: {relative}")
        row_count, header = _csv_contract(path)
        expected_columns = json.loads(entry["columns"])
        if header != expected_columns:
            raise ValidationError(f"{relative}: schema mismatch {header} != {expected_columns}")
        if row_count != int(entry["row_count"]):
            raise ValidationError(f"{relative}: row count {row_count} != {entry['row_count']}")
        digest = sha256(path)
        if digest != entry["sha256"]:
            raise ValidationError(f"{relative}: SHA-256 mismatch")
        total_rows += row_count
        total_bytes += path.stat().st_size

    hardware_path = repo_root / "data" / "metadata" / "hardware.csv"
    with hardware_path.open(newline="", encoding="utf-8-sig") as handle:
        hardware = list(csv.DictReader(handle))
    if len(hardware) != 7:
        raise ValidationError(f"Expected 7 hardware metadata rows, found {len(hardware)}")
    by_device = {row["device"]: row for row in hardware}
    if len(by_device) != 7:
        raise ValidationError("Duplicate hardware metadata device")
    for device in ("Apple M4 ANE", "Apple M4 CPU"):
        row = by_device[device]
        if row["s7_included"].lower() != "false" or row["s8_included"].lower() != "false":
            raise ValidationError(f"{device}: optional metadata components must be excluded")
    return {
        "measurement_files": len(entries),
        "measurement_rows": total_rows,
        "measurement_bytes": total_bytes,
        "hardware_rows": len(hardware),
        "manifest_sha256": sha256(manifest_path),
    }


def scan_public_tree(repo_root: Path) -> dict[str, object]:
    excluded_parts = {".git", ".venv", "__pycache__", ".pytest_cache"}
    checked = 0
    findings: list[dict[str, str]] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file() or any(part in excluded_parts for part in path.parts):
            continue
        checked += 1
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        relative = str(path.relative_to(repo_root))
        for kind, pattern in (
            ("email", EMAIL_RE),
            ("absolute_user_path", ABSOLUTE_PATH_RE),
            ("credential_like_assignment", SECRET_RE),
        ):
            match = pattern.search(text)
            if match:
                findings.append({"file": relative, "kind": kind, "match": match.group(0)[:80]})
    if findings:
        raise ValidationError(f"Public-tree safety scan failed: {findings[:5]}")
    return {"files_checked": checked, "findings": findings}


def validate_inputs(repo_root: Path) -> dict[str, object]:
    result = {
        "data": validate_data_manifest(repo_root),
        "public_tree_scan": scan_public_tree(repo_root),
        "status": "PASS",
    }
    output = repo_root / "artifacts" / "audits" / "input_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
