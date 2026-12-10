#!/usr/bin/env python3
"""Checkpointed download of authoritative PDBx/mmCIF files for PoseX cases."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


def valid_cif(path: Path, pdb_id: str) -> bool:
    if not path.is_file() or path.stat().st_size < 1000:
        return False
    head = path.read_bytes()[:200].lower()
    return f"data_{pdb_id.lower()}".encode() in head


def fetch(pdb_id: str, outdir: Path, timeout: int) -> dict:
    output = outdir / f"{pdb_id}.cif"
    if valid_cif(output, pdb_id):
        return {"pdb_id": pdb_id, "status": "ok", "resumed": True, "bytes": output.stat().st_size}
    urls = [
        f"https://files.rcsb.org/download/{pdb_id}.cif",
        f"https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb_id.lower()}.cif",
    ]
    error = ""
    for url in urls:
        temporary = output.with_suffix(f".cif.tmp.{os.getpid()}")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "ACR-Dock-reproducibility/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                temporary.write_bytes(response.read())
            if not valid_cif(temporary, pdb_id):
                raise ValueError("downloaded content is not the requested mmCIF")
            os.replace(temporary, output)
            return {
                "pdb_id": pdb_id, "status": "ok", "resumed": False,
                "bytes": output.stat().st_size, "url": url,
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            }
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            error = f"{type(exc).__name__}: {exc}"
    return {"pdb_id": pdb_id, "status": "error", "resumed": False, "error": error}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fault-after", type=int)
    args = parser.parse_args()
    project = Path.cwd().resolve()
    outdir = args.outdir.resolve(); outdir.relative_to(project)
    summary = args.summary.resolve(); summary.relative_to(project)
    table = pd.read_csv(args.manifest)
    ids = sorted(set(table["pdb_id"].astype(str).str.upper()))
    if args.limit is not None:
        ids = ids[:args.limit]
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, pdb_id, outdir, args.timeout) for pdb_id in ids]
        for future in as_completed(futures):
            rows.append(future.result())
            if args.fault_after is not None and len(rows) >= args.fault_after:
                for pending in futures: pending.cancel()
                raise RuntimeError(f"injected fault after {len(rows)} completed downloads")
    result = {
        "requested": len(ids), "ok": sum(row["status"] == "ok" for row in rows),
        "failed": sum(row["status"] != "ok" for row in rows), "rows": sorted(rows, key=lambda row: row["pdb_id"]),
    }
    temporary = summary.with_suffix(summary.suffix + f".tmp.{os.getpid()}")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, summary)
    print(json.dumps({key: result[key] for key in ("requested", "ok", "failed")}, indent=2))
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
