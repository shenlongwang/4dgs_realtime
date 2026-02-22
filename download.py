#!/usr/bin/env python3
import argparse
import logging
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from pipeline_utils import StageTimer, ensure_dir, mark_stage_done, setup_logging, sorted_camera_files

GITHUB_API = "https://api.github.com/repos/facebookresearch/Neural_3D_Video/releases"


def _http_get_json(url: str) -> Dict:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "gsplat-streaming-agent",
        },
    )
    with urllib.request.urlopen(req) as resp:
        import json

        return json.loads(resp.read().decode("utf-8"))


def list_release_assets(tag: Optional[str]) -> Dict:
    if tag:
        return _http_get_json(f"{GITHUB_API}/tags/{tag}")
    return _http_get_json(f"{GITHUB_API}/latest")


def _download_with_resume(url: str, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    if out_path.exists() and out_path.stat().st_size > 0:
        return

    tmp = out_path.with_suffix(out_path.suffix + ".part")
    if tmp.exists():
        tmp.unlink()

    logging.info("Downloading %s -> %s", url, out_path)
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.rename(out_path)


def _extract_zip(zip_path: Path, dst_root: Path) -> None:
    logging.info("Extracting %s", zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst_root)


def _sequence_ready(sequence_dir: Path) -> bool:
    return (sequence_dir / "poses_bounds.npy").exists() and len(sorted_camera_files(sequence_dir)) > 0


def _match_assets(sequence: str, assets: List[Dict]) -> List[Dict]:
    seq_low = sequence.lower()
    exact = [a for a in assets if a["name"].lower() == f"{seq_low}.zip"]
    if exact:
        return exact

    pref = [a for a in assets if a["name"].lower().startswith(seq_low)]
    if pref:
        return sorted(pref, key=lambda x: x["name"])

    regex = re.compile(rf"^{re.escape(seq_low)}.*\\.zip$", re.IGNORECASE)
    return [a for a in assets if regex.match(a["name"])]


def run(
    sequence: str,
    dataset_root: Path,
    cache_dir: Path,
    release_tag: Optional[str],
    overwrite: bool,
) -> Dict:
    ensure_dir(dataset_root)
    ensure_dir(cache_dir)
    sequence_dir = dataset_root / sequence

    if _sequence_ready(sequence_dir) and not overwrite:
        logging.info("Dataset already available at %s, skipping download.", sequence_dir)
        return {
            "sequence": sequence,
            "dataset_dir": str(sequence_dir),
            "status": "skipped_existing",
        }

    release = list_release_assets(release_tag)
    assets = release.get("assets", [])
    matched = _match_assets(sequence, assets)
    if not matched:
        raise RuntimeError(
            f"No release asset found for sequence '{sequence}' in release '{release.get('tag_name')}'."
        )

    downloaded = []
    for asset in matched:
        name = asset["name"]
        url = asset["browser_download_url"]
        local = cache_dir / name
        _download_with_resume(url, local)
        _extract_zip(local, dataset_root)
        downloaded.append({"name": name, "url": url, "local": str(local)})

    if not _sequence_ready(sequence_dir):
        found_dirs = sorted([p.name for p in dataset_root.iterdir() if p.is_dir()])
        raise RuntimeError(
            f"Extraction complete, but expected {sequence_dir} with poses/cams not found. "
            f"Existing dirs: {found_dirs[:20]}"
        )

    return {
        "sequence": sequence,
        "dataset_dir": str(sequence_dir),
        "release_tag": release.get("tag_name"),
        "release_name": release.get("name"),
        "downloaded_assets": downloaded,
        "status": "downloaded",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Neural 3D Video release assets.")
    parser.add_argument("--sequence", required=True, help="Sequence name, e.g. coffee_martini")
    parser.add_argument("--dataset-root", default="dataset", help="Dataset root directory")
    parser.add_argument("--cache-dir", default="dataset/.cache", help="Downloaded asset cache")
    parser.add_argument("--release-tag", default=None, help="GitHub release tag (default: latest)")
    parser.add_argument("--overwrite", action="store_true", help="Force re-download/re-extract")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    marker = Path(args.dataset_root) / args.sequence / ".download_done.json"
    if marker.exists() and not args.overwrite:
        logging.info("Download marker found: %s", marker)
        return

    with StageTimer("download") as t:
        meta = run(
            sequence=args.sequence,
            dataset_root=Path(args.dataset_root),
            cache_dir=Path(args.cache_dir),
            release_tag=args.release_tag,
            overwrite=args.overwrite,
        )
    meta["seconds"] = t.seconds
    mark_stage_done(marker, meta)
    logging.info("Download stage done in %.3fs", t.seconds)


if __name__ == "__main__":
    main()
