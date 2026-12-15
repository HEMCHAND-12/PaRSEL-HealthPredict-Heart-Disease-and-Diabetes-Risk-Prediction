"""Inspect all published smote-variants release archives without installing them.

Static class discovery is not a claim that historical dependencies are installable.
No experiment is fitted and no result ledger is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from urllib.request import urlopen

TARGETS = ("ProWRAS", "LoRAS", "MWMOTE", "RWOS", "RWO_sampling", "ProWSyn")


def inspect_release(item):
    version, files = item
    if not files:
        return {"version": version, "error": "No published archive"}
    entry = min(files, key=lambda f: (f["packagetype"] != "bdist_wheel", f["size"]))
    result = {"version": version, "filename": entry["filename"], "url": entry["url"],
              "requires_python": entry.get("requires_python"), "yanked": entry.get("yanked", False)}
    try:
        with urlopen(entry["url"], timeout=30) as response:
            payload = response.read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != entry["digests"]["sha256"]:
            raise ValueError("Archive SHA-256 mismatch")
        result["sha256"] = digest
        if zipfile.is_zipfile(io.BytesIO(payload)):
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                sources = [(name, archive.read(name)) for name in archive.namelist() if name.endswith(".py")]
        else:
            with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
                sources = [(member.name, archive.extractfile(member).read()) for member in archive.getmembers()
                           if member.isfile() and member.name.endswith(".py")]
        result["classes"] = {name: [path for path, source in sources
                                    if re.search(rb"\bclass\s+" + name.encode() + rb"\b", source)] for name in TARGETS}
    except Exception as error:  # noqa: BLE001 — retain failed audit evidence, never imply absence
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with urlopen("https://pypi.org/pypi/smote-variants/json", timeout=30) as response:
        metadata = json.load(response)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(inspect_release, metadata["releases"].items()))
    data = {"timestamp_utc": datetime.now(UTC).isoformat(), "kind": "static source archive audit, not installation test",
            "releases": rows}
    with open(args.output, "w") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    print(f"Audited {len(rows)} published releases; errors={sum('error' in r for r in rows)}")
    for name in TARGETS:
        print(name, [r["version"] for r in rows if r.get("classes", {}).get(name)])


if __name__ == "__main__":
    main()
