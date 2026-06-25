# Dataset

## Source

This project uses selected metadata from the Hugging Face dataset:

`Stary108/Extreme_Driving_Conditions_Dataset`

Dataset page: https://huggingface.co/datasets/Stary108/Extreme_Driving_Conditions_Dataset

The dataset card describes a multi-modal extreme-driving dataset with synchronized camera, depth, LiDAR, GPS, and vehicle-state metadata. This project uses only the non-media metadata needed for IMU-style modeling.

## Access

The dataset requires accepting the Hugging Face dataset access conditions. The downloader supports:

- `HF_TOKEN` environment variable
- `huggingface-cli login`

No Hugging Face token is stored in this repository.

## Used Subsets

The modeling notebook focuses on:

- `train/Normal_Driving`
- `val/Normal_Driving`
- `train/Critical_Driving`
- `val/Critical_Driving`

Other scene categories are excluded from this binary experiment:

- `Complex_Traffic_Driving`
- `Low_Light_Driving`
- `Rain_Driving`
- `Snow_Driving`

## Used Features

Only three vehicle-state features are used:

- `yaw_rate`
- `accel_raw_x_g`
- `accel_raw_y_g`

The project intentionally excludes camera images, videos, depth arrays, LiDAR arrays, and GPS features from model inputs.

## Recreate Data

```bash
python download_extreme_driving_non_media.py --out extreme_driving_non_media --extract-tars --subset train/Normal_Driving --subset val/Normal_Driving --subset train/Critical_Driving --subset val/Critical_Driving
```

Then run the notebook or extraction script to build IMU windows.
