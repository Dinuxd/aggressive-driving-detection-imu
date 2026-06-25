from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract IMU rows from downloaded metadata.jsonl files.")
    parser.add_argument("--metadata-root", type=Path, default=Path("extreme_driving_non_media"))
    parser.add_argument("--out", type=Path, default=Path("combined_extreme_driving_imu.csv"))
    return parser.parse_args()


def state_value(record: dict, name: str, index: int):
    state = record.get("state")
    if isinstance(state, list) and len(state) > index:
        return state[index]
    return record.get(name)


def read_metadata_file(path: Path) -> list[dict]:
    episode_name = path.parent.name
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append(
                {
                    "episode": episode_name,
                    "speed": state_value(record, "speed", 0),
                    "yaw_rate": state_value(record, "yaw_rate", 1),
                    "accel_raw_x_g": state_value(record, "accel_raw_x", 2),
                    "accel_raw_y_g": state_value(record, "accel_raw_y", 3),
                    "gps_v_north": state_value(record, "gps_v_north", 4),
                    "gps_v_east": state_value(record, "gps_v_east", 5),
                    "gps_yaw_abs": state_value(record, "gps_yaw_abs", 6),
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    metadata_files = sorted(args.metadata_root.rglob("metadata.jsonl"))
    rows = []
    for path in metadata_files:
        rows.extend(read_metadata_file(path))

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Parsed {len(metadata_files)} metadata files")
    print(f"Saved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
