from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from datasets import load_dataset


DATASET_ID = "Stary108/Extreme_Driving_Conditions_Dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream IMU-style vehicle-state rows from Hugging Face.")
    parser.add_argument("--split", default="train", help="Dataset split to stream.")
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for testing.")
    parser.add_argument("--out", type=Path, default=Path("master_extreme_driving_imu.csv"))
    return parser.parse_args()


def state_value(item: dict, name: str, index: int):
    state = item.get("state")
    if isinstance(state, (list, tuple)) and len(state) > index:
        return state[index]
    return item.get(name)


def main() -> None:
    args = parse_args()
    token = os.getenv("HF_TOKEN") or True
    dataset = load_dataset(DATASET_ID, streaming=True, token=token)

    rows = []
    for index, item in enumerate(dataset[args.split], start=1):
        rows.append(
            {
                "speed": state_value(item, "speed", 0),
                "yaw_rate": state_value(item, "yaw_rate", 1),
                "accel_raw_x_g": state_value(item, "accel_raw_x", 2),
                "accel_raw_y_g": state_value(item, "accel_raw_y", 3),
                "gps_v_north": state_value(item, "gps_v_north", 4),
                "gps_v_east": state_value(item, "gps_v_east", 5),
                "gps_yaw_abs": state_value(item, "gps_yaw_abs", 6),
            }
        )
        if args.limit and index >= args.limit:
            break

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
