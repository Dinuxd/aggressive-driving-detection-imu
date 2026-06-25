from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


STATE_COLUMNS = [
    "speed_kmh",
    "yaw_rate",
    "accel_raw_x_g",
    "accel_raw_y_g",
    "gps_v_north_mps",
    "gps_v_east_mps",
    "gps_yaw_abs_deg",
]

ACTION_COLUMNS = [
    "delta_x_m",
    "delta_y_m",
    "delta_yaw_rad",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract IMU/GPS/action rows from Extreme Driving metadata.jsonl files."
    )
    parser.add_argument(
        "--data-root",
        default="extreme_driving_non_media",
        help="Folder created by download_extreme_driving_non_media.py.",
    )
    parser.add_argument(
        "--out",
        default="extreme_driving_imu.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--critical-only",
        action="store_true",
        help="Keep only Critical_Driving episodes.",
    )
    return parser.parse_args()


def path_parts(metadata_path: Path, root: Path) -> dict[str, str]:
    rel = metadata_path.relative_to(root)
    parts = rel.parts
    return {
        "split": parts[0] if len(parts) > 0 else "",
        "category": parts[1] if len(parts) > 1 else "",
        "sub_scene": parts[2] if len(parts) > 2 else "",
        "episode": parts[3] if len(parts) > 3 else metadata_path.parent.name,
    }


def read_episode_rows(
    metadata_path: Path, root: Path, critical_only: bool
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    episode_info = path_parts(metadata_path, root)
    is_critical = episode_info["category"] == "Critical_Driving"

    if critical_only and not is_critical:
        return rows

    with metadata_path.open("r", encoding="utf-8") as handle:
        for frame_idx, line in enumerate(handle):
            if not line.strip():
                continue
            frame = json.loads(line)
            state = frame.get("state") or []
            action = frame.get("action") or []

            if len(state) < 7:
                continue

            row: dict[str, object] = {
                **episode_info,
                "frame_idx": frame_idx,
                "prompt": frame.get("prompt", ""),
                "is_critical_driving": is_critical,
            }
            row.update(dict(zip(STATE_COLUMNS, state[:7])))
            row.update(dict(zip(ACTION_COLUMNS, action[:3])))
            rows.append(row)

    return rows


def main() -> None:
    args = parse_args()
    root = Path(args.data_root).resolve()
    output = Path(args.out).resolve()
    metadata_files = sorted(root.rglob("metadata.jsonl"))

    if not metadata_files:
        raise SystemExit(f"No metadata.jsonl files found under {root}")

    fieldnames = [
        "split",
        "category",
        "sub_scene",
        "episode",
        "frame_idx",
        *STATE_COLUMNS,
        *ACTION_COLUMNS,
        "prompt",
        "is_critical_driving",
    ]

    total_rows = 0
    used_episodes = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for metadata_path in metadata_files:
            rows = read_episode_rows(metadata_path, root, args.critical_only)
            if rows:
                used_episodes += 1
            writer.writerows(rows)
            total_rows += len(rows)

    print(f"Wrote {total_rows} rows from {used_episodes} episode(s) to {output}")


if __name__ == "__main__":
    main()
