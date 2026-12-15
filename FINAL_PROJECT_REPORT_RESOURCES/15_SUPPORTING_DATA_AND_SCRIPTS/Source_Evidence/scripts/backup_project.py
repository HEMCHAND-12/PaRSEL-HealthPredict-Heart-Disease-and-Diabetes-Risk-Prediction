"""Back up project evidence; exclude environments and disposable runtime state."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".cache", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules", "completion_training_cache"}


def archive(root, output, commit):
    root, output = root.resolve(), output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Backup destination must be outside the project")
    output.parent.mkdir(parents=True, exist_ok=True)
    count, skipped = 0, []
    # Exclusive creation protects the staging file; single_backup replaces
    # the previous snapshot only after the new ZIP passes verification.
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith((".venv", "venv"))
                             and not (Path(directory) / d).is_symlink())
            for name in sorted(files):
                path = Path(directory) / name
                relative = path.relative_to(root)
                transient_lock = path.suffix == ".lock" and relative.parts[0] in {"logs", ".git"}
                if path.is_symlink() or path.suffix in {".zip", ".pyc"} or transient_lock:
                    skipped.append(str(relative))
                    continue
                target.write(path, root.name + "/" + str(relative))
                count += 1
    with zipfile.ZipFile(output) as target:
        damaged = target.testzip()
    if damaged:
        raise RuntimeError(f"Backup CRC verification failed: {damaged}")
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    record = {"path": str(output), "sha256": digest, "files": count, "bytes": output.stat().st_size,
              "commit": commit, "verified_crc": True,
              "scope": "Project, Git history, datasets, saved models, ledgers, historical prediction evidence, source code and configuration data. Excludes environments, disposable training/runtime caches, redundant ZIP archives, symlinks and transient lock files.",
              "skipped_files": skipped}
    return record


def single_backup(root, destination, commit):
    """Replace the single snapshot only after its replacement passes checks."""
    root, destination = root.resolve(), destination.resolve()
    if destination.is_relative_to(root):
        raise ValueError("Backup destination must be outside the project")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "PaRSEL_project_backup.zip"
    with tempfile.TemporaryDirectory(prefix=".parsel-backup-", dir=destination) as temporary:
        staged = Path(temporary) / output.name
        record = archive(root, staged, commit)
        with staged.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(staged, output)
    record.update(path=str(output), single_snapshot=True,
                  created_at=datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds"))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path.home() / "Desktop")
    args = parser.parse_args()
    from scripts.run_queue import QueueLock
    with QueueLock(ROOT / "logs" / "master.lock"), QueueLock(ROOT / "logs" / "queue.lock"):
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        record = single_backup(ROOT, args.destination, commit)
        metadata = ROOT / "results" / "backup_manifest.json"
        metadata.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({k: record[k] for k in ("path", "sha256", "files", "bytes", "commit", "verified_crc")}, indent=2))


if __name__ == "__main__":
    main()
