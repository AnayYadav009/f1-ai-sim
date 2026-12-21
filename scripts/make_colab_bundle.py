"""Build bundle/stage3_colab.zip with code, tracks, tests, demos, and MANIFEST.json (no git required on Colab)."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent

INCLUDE_DIRS = ("sim", "training", "scripts", "tests", "tracks", "colab")
INCLUDE_FILES = ("pytest.ini", "requirements-colab.txt", "requirements.txt", "prd.md")
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", ".git", "checkpoints", "runs", "bundle", "models"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> tuple[str | None, str | None]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip()
        diff_bytes = subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT_DIR)
        return head, _sha256_bytes(diff_bytes)
    except Exception:
        return None, None


def collect_bundle_files(include_demos: bool = True) -> list[Path]:
    files: list[Path] = []
    for rel in INCLUDE_FILES:
        p = ROOT_DIR / rel
        if p.is_file():
            files.append(p)
    for dname in INCLUDE_DIRS:
        dpath = ROOT_DIR / dname
        if not dpath.is_dir():
            continue
        for p in sorted(dpath.rglob("*")):
            if not p.is_file():
                continue
            if any(part in EXCLUDE_PARTS for part in p.parts):
                continue
            if p.suffix in {".pyc", ".pyo"}:
                continue
            files.append(p)
    if include_demos:
        data_dir = ROOT_DIR / "data"
        if data_dir.is_dir():
            for p in sorted(data_dir.glob("*")):
                if p.is_file() and (p.suffix in {".npz", ".json"}):
                    files.append(p)
    return files


def build_bundle(out_zip: Path, include_demos: bool = True) -> dict[str, Any]:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = collect_bundle_files(include_demos=include_demos)
    head_commit, diff_sha = _git_info()

    file_hashes: dict[str, str] = {}
    total_bytes = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel = p.relative_to(ROOT_DIR).as_posix()
            file_hashes[rel] = _sha256_file(p)
            total_bytes += p.stat().st_size
            zf.write(p, arcname=rel)

        manifest: dict[str, Any] = {
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "git_base_commit": head_commit,
            "git_diff_sha256": diff_sha,
            "include_demos": include_demos,
            "total_files": len(file_hashes),
            "total_uncompressed_bytes": total_bytes,
            "file_sha256": file_hashes,
        }
        zf.writestr("MANIFEST.json", json.dumps(manifest, indent=2))

    manifest["zip_path"] = str(out_zip)
    manifest["zip_size_bytes"] = out_zip.stat().st_size
    return manifest


def verify_bundle_dir(root_dir: Path) -> tuple[bool, list[str]]:
    manifest_path = root_dir / "MANIFEST.json"
    if not manifest_path.exists():
        return False, ["Missing MANIFEST.json"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, expected in manifest.get("file_sha256", {}).items():
        fp = root_dir / rel
        if not fp.exists():
            errors.append(f"Missing: {rel}")
        elif _sha256_file(fp) != expected:
            errors.append(f"Hash mismatch: {rel}")
    return len(errors) == 0, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Colab code+demo bundle with MANIFEST.json.")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "bundle" / "stage3_colab.zip")
    parser.add_argument("--no-demos", action="store_true", help="Exclude data/*.npz from bundle")
    parser.add_argument("--verify-dir", type=Path, default=None, help="Verify an unzipped bundle directory")
    args = parser.parse_args()

    if args.verify_dir is not None:
        ok, errs = verify_bundle_dir(args.verify_dir)
        print(f"Verify {args.verify_dir}: ok={ok} errors={len(errs)}")
        for e in errs[:20]:
            print(" ", e)
        sys.exit(0 if ok else 1)

    manifest = build_bundle(args.out, include_demos=not args.no_demos)
    print(
        f"Built {manifest['zip_path']} ({manifest['zip_size_bytes'] / (1024*1024):.2f} MB, "
        f"{manifest['total_files']} files, git_head={manifest['git_base_commit']}, "
        f"git_diff_sha={manifest['git_diff_sha256']})"
    )


if __name__ == "__main__":
    main()
