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
PASSWORD_RE = re.compile(r"\b(?:password|passwd)\s*[:=]\s*['\"]?[^\s'\"{}$<]{4,}", re.IGNORECASE)
PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")
SHELL_PROMPT_RE = re.compile(r"\b[\w.-]+@[\w.-]+:(?:~(?:/|[#$\s])|/)")
PRIVATE_ADDRESS_RE = re.compile(
    r"\b(?:ssh://|https?://|ssh\s+(?:[\w.-]+@)?)(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))"
    r"(?:\.\d{1,3}){2}\b", re.IGNORECASE
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_files(folder: Path):
    """List package files without local Python caches or Finder metadata."""
    for path in sorted(folder.rglob("*")):
        if (path.is_file() and path.name != ".DS_Store"
                and "__pycache__" not in path.relative_to(folder).parts):
            yield path


def run_artifacts(repo_root: Path):
    """The verifier writes its two reports after the run manifest is sealed."""
    folder = repo_root / "artifacts" / "revision"
    reports = {folder / "audits" / filename for filename in
               ("run_manifest.json", "verification_results.json", "verification_report.md")}
    return (path for path in release_files(folder) if path not in reports)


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
    if not entries:
        raise ValidationError("Measurement manifest is empty")

    seen: set[str] = set()
    total_rows = 0
    total_bytes = 0
    for entry in entries:
        relative = entry["public_path"]
        if "classification/resolution/" in relative.replace("\\", "/"):
            raise ValidationError("The active manifest still includes a Resolution Sweep input")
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
        with path.open(newline="", encoding="utf-8-sig") as handle:
            if any(row["scenario"] != entry["scenario"] for row in csv.DictReader(handle) if row.get("scenario")):
                raise ValidationError(f"{relative}: scenario mismatch")
        if header != expected_columns:
            raise ValidationError(f"{relative}: schema mismatch {header} != {expected_columns}")
        if row_count != int(entry["row_count"]):
            raise ValidationError(f"{relative}: row count {row_count} != {entry['row_count']}")
        digest = sha256(path)
        if digest != entry["sha256"]:
            raise ValidationError(f"{relative}: SHA-256 mismatch")
        total_rows += row_count
        total_bytes += path.stat().st_size

    actual_inputs = {
        path.relative_to(repo_root).as_posix()
        for task in ("classification", "detection")
        for path in (repo_root / "data" / task).rglob("*.csv")
        if "resolution" not in path.relative_to(repo_root / "data").parts
    }
    if actual_inputs != seen:
        raise ValidationError(
            f"Manifest coverage mismatch: missing={sorted(actual_inputs - seen)}, "
            f"unexpected={sorted(seen - actual_inputs)}"
        )
    fixed_n_result = validate_fixed_n_inputs(repo_root)

    hardware_path = repo_root / "data" / "metadata" / "hardware.csv"
    with hardware_path.open(newline="", encoding="utf-8-sig") as handle:
        hardware = list(csv.DictReader(handle))
    by_device = {row["device"]: row for row in hardware}
    if not hardware or len(by_device) != len(hardware):
        raise ValidationError("Duplicate hardware metadata device")
    return {
        "measurement_files": len(entries),
        "measurement_rows": total_rows,
        "measurement_bytes": total_bytes,
        "hardware_rows": len(hardware),
        "manifest_sha256": sha256(manifest_path),
        "fixed_n": fixed_n_result,
    }


def validate_fixed_n_inputs(repo_root: Path) -> dict:
    """Require one measurement at every declared (device, model, N) coordinate."""
    from .paper_config import load
    config = load()
    counts = {}
    for task in ("classification", "detection"):
        fixed = config[task]["fixed_n"]
        devices = config["uds" if task == "classification" else task]["cohort_devices"]
        expected = {(d, m, n) for d in devices for m in fixed["models"] for n in fixed["levels"]}
        path = repo_root / "data" / task / "fixed_n/multi_stream.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        keys = {(r["accelerator_type"], r["benchmark_model"], int(r["query_samples"])) for r in rows}
        if keys != expected or len(rows) != len(expected):
            raise ValidationError(f"Unexpected fixed-N cells for {task}")
        counts[task] = len(rows)
    return counts


def scan_public_tree(repo_root: Path) -> dict[str, object]:
    excluded_parts = {".git", ".venv", "__pycache__", ".pytest_cache"}
    checked = 0
    findings: list[dict[str, str]] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file() or any(part in excluded_parts for part in path.parts):
            continue
        checked += 1
        relative = path.relative_to(repo_root)
        if (".ssh" in relative.parts or path.name.lower() in
                {"device ssh information.txt", "id_rsa", "id_ecdsa", "id_ed25519", "known_hosts", "authorized_keys"}
                or path.suffix.lower() in {".ppk", ".key", ".p12", ".pfx"}):
            findings.append({"file": relative.as_posix(), "kind": "private_connection_file"})
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for kind, pattern in (
            ("email", EMAIL_RE),
            ("absolute_user_path", ABSOLUTE_PATH_RE),
            ("credential_like_assignment", SECRET_RE),
            ("password_assignment", PASSWORD_RE),
            ("private_key", PRIVATE_KEY_RE),
            ("private_shell_prompt", SHELL_PROMPT_RE),
            ("private_connection_address", PRIVATE_ADDRESS_RE),
        ):
            if pattern.search(text):
                findings.append({"file": relative.as_posix(), "kind": kind})
    if findings:
        raise ValidationError(f"Public-tree safety scan failed: {findings[:5]}")
    return {"files_checked": checked, "findings": findings}


def validate_inputs(repo_root: Path) -> dict[str, object]:
    result = {
        "data": validate_data_manifest(repo_root),
        "public_tree_scan": scan_public_tree(repo_root),
        "status": "PASS",
    }
    output = repo_root / "artifacts" / "revision" / "audits" / "input_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
