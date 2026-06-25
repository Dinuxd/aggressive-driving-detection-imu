from __future__ import annotations

import argparse
import fnmatch
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


REPO_ID = "Stary108/Extreme_Driving_Conditions_Dataset"
REPO_TYPE = "dataset"

ROOT_PATTERNS = [
    "README*",
    ".gitattributes",
    "data_anno_release/**",
]

EPISODE_TEXT_PATTERNS = [
    "**/metadata.jsonl",
    "**/episode_annotation.json",
    "**/coc_step_annotations*.jsonl",
    "**/calibration.json",
]

ARRAY_PATTERNS = [
    "**/depth/*.npy",
    "**/lidar/*.npy",
]

MEDIA_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
}

MEDIA_IGNORE_PATTERNS = [
    "**/images/**",
    "**/zed/right/**",
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.mp4",
    "*.avi",
    "*.mov",
    "*.mkv",
]

EPISODE_TEXT_NAMES = {
    "metadata.jsonl",
    "episode_annotation.json",
    "coc_step_annotations.jsonl",
    "coc_step_annotations_en.jsonl",
    "coc_step_annotations.log.jsonl",
    "calibration.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download non-media files from the Extreme Driving Conditions dataset."
    )
    parser.add_argument(
        "--out",
        default="extreme_driving_non_media",
        help="Output folder for selected files.",
    )
    parser.add_argument(
        "--include-arrays",
        action="store_true",
        help="Also keep depth/*.npy and lidar/*.npy. This can still be large.",
    )
    parser.add_argument(
        "--extract-tars",
        action="store_true",
        help=(
            "Process packed episode .tar files one by one and extract only selected "
            "non-media files. Needed for full 589-episode metadata."
        ),
    )
    parser.add_argument(
        "--subset",
        action="append",
        default=[],
        help=(
            "Optional repo path prefix to process from tars, e.g. "
            "train/Critical_Driving. Can be used multiple times."
        ),
    )
    parser.add_argument(
        "--limit-tars",
        type=int,
        default=None,
        help="Optional limit for testing the tar extraction flow.",
    )
    return parser.parse_args()


def normalize_subset(subset: str) -> str:
    return subset.strip("/").replace("\\", "/")


def in_requested_subset(repo_path: str, subsets: list[str]) -> bool:
    if not subsets:
        return True
    return any(repo_path == subset or repo_path.startswith(f"{subset}/") for subset in subsets)


def member_is_wanted(member_name: str, include_arrays: bool) -> bool:
    path = PurePosixPath(member_name)
    suffix = path.suffix.lower()
    if suffix in MEDIA_EXTENSIONS:
        return False
    if path.name in EPISODE_TEXT_NAMES:
        return True
    if include_arrays:
        return (
            fnmatch.fnmatch(member_name, "depth/*.npy")
            or fnmatch.fnmatch(member_name, "lidar/*.npy")
            or fnmatch.fnmatch(member_name, "*/depth/*.npy")
            or fnmatch.fnmatch(member_name, "*/lidar/*.npy")
        )
    return False


def safe_output_path(out_dir: Path, tar_repo_path: str, member_name: str) -> Path:
    tar_rel = PurePosixPath(tar_repo_path).with_suffix("")
    member_rel = PurePosixPath(member_name)

    # Many tars contain either "episode_x/file" or just "file".
    if member_rel.parts and member_rel.parts[0] == tar_rel.name:
        member_rel = PurePosixPath(*member_rel.parts[1:])

    dest = out_dir.joinpath(*tar_rel.parts, *member_rel.parts)
    resolved_dest = dest.resolve()
    resolved_out = out_dir.resolve()
    if resolved_out not in resolved_dest.parents and resolved_dest != resolved_out:
        raise ValueError(f"Refusing unsafe tar path: {member_name}")
    return dest


def extract_selected_members(
    tar_path: Path, tar_repo_path: str, out_dir: Path, include_arrays: bool
) -> int:
    extracted = 0
    with tarfile.open(tar_path, "r") as archive:
        for member in archive:
            if not member.isfile() or not member_is_wanted(member.name, include_arrays):
                continue

            dest = safe_output_path(out_dir, tar_repo_path, member.name)
            if dest.exists():
                continue

            source = archive.extractfile(member)
            if source is None:
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            with source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)
            extracted += 1
    return extracted


def tar_already_extracted(out_dir: Path, tar_repo_path: str) -> bool:
    episode_dir = out_dir.joinpath(*PurePosixPath(tar_repo_path).with_suffix("").parts)
    return (episode_dir / "metadata.jsonl").exists()


def download_loose_files(out_dir: Path, include_arrays: bool) -> None:
    allow_patterns = ROOT_PATTERNS + EPISODE_TEXT_PATTERNS
    if include_arrays:
        allow_patterns += ARRAY_PATTERNS

    print("Downloading loose non-media files...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        local_dir=out_dir,
        token=True,
        allow_patterns=allow_patterns,
        ignore_patterns=MEDIA_IGNORE_PATTERNS,
        max_workers=8,
    )


def process_tar_files(
    out_dir: Path, include_arrays: bool, subsets: list[str], limit_tars: int | None
) -> None:
    api = HfApi()
    repo_files = api.list_repo_files(REPO_ID, repo_type=REPO_TYPE, token=True)
    tar_files = [
        path
        for path in repo_files
        if path.endswith(".tar") and in_requested_subset(path, subsets)
    ]

    if limit_tars is not None:
        tar_files = tar_files[:limit_tars]

    print(f"Processing {len(tar_files)} tar file(s)...")
    with tempfile.TemporaryDirectory(prefix="extreme_driving_tar_") as tmp:
        tmp_dir = Path(tmp)
        for index, repo_path in enumerate(tar_files, start=1):
            print(f"[{index}/{len(tar_files)}] {repo_path}")
            if tar_already_extracted(out_dir, repo_path) and not include_arrays:
                print("  already extracted; skipping")
                continue

            try:
                local_tar = Path(
                    hf_hub_download(
                        repo_id=REPO_ID,
                        repo_type=REPO_TYPE,
                        filename=repo_path,
                        local_dir=tmp_dir,
                        local_dir_use_symlinks=False,
                        token=True,
                    )
                )
            except OSError as exc:
                print(f"  download failed ({exc}); retrying with force_download=True")
                local_tar = Path(
                    hf_hub_download(
                        repo_id=REPO_ID,
                        repo_type=REPO_TYPE,
                        filename=repo_path,
                        local_dir=tmp_dir,
                        local_dir_use_symlinks=False,
                        token=True,
                        force_download=True,
                    )
                )

            count = extract_selected_members(local_tar, repo_path, out_dir, include_arrays)
            print(f"  extracted {count} selected file(s)")
            local_tar.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out).resolve()
    subsets = [normalize_subset(subset) for subset in args.subset]

    out_dir.mkdir(parents=True, exist_ok=True)
    download_loose_files(out_dir, args.include_arrays)

    if args.extract_tars:
        process_tar_files(out_dir, args.include_arrays, subsets, args.limit_tars)

    print(f"Done. Selected files are in: {out_dir}")


if __name__ == "__main__":
    main()
