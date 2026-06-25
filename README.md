# Aggressive Driving Detection from IMU Signals

Machine learning project for classifying normal versus aggressive driving behavior using a small set of vehicle dynamics signals from IMU-style metadata.

This project is best described as a sensor-based ML / tabular time-window classification project. It uses yaw rate and raw acceleration signals, not camera images, LiDAR point clouds, or full video streams.

## Problem

Detect aggressive or critical driving behavior from short IMU windows.

Labels:

- `0 = normal` from `Normal_Driving`
- `1 = aggressive` from `Critical_Driving`

## Dataset

The dataset source is the Hugging Face dataset:

`Stary108/Extreme_Driving_Conditions_Dataset`

Dataset page: https://huggingface.co/datasets/Stary108/Extreme_Driving_Conditions_Dataset

The project uses selected non-media metadata files from the dataset. Camera images, videos, depth arrays, LiDAR arrays, and full raw dataset folders are intentionally excluded from this GitHub repository.

The downloader script uses Hugging Face authentication through `HF_TOKEN` or `huggingface-cli login`. No token is stored in this repo.

## Methodology

1. Download selected non-media metadata from Hugging Face.
2. Extract per-frame vehicle state from `metadata.jsonl`.
3. Keep only IMU-style features:
   - `yaw_rate`
   - `accel_raw_x_g`
   - `accel_raw_y_g`
4. Build 2-second windows at 4 Hz.
5. Compare several models:
   - Rule-based IMU threshold
   - Logistic regression
   - SVM RBF
   - Random Forest
   - ExtraTrees
   - XGBoost
   - LightGBM
   - CatBoost
   - Optuna-tuned XGBoost
   - ROCKET-style time-series features
   - Optional TensorFlow sequence models
6. Select the best model by validation metrics.
7. Evaluate on the final validation split.
8. Save the best model, feature names, config, metrics, and error cases.

## Final Model

The selected model is:

`Optuna XGBoost`

Included final artifacts:

- `models/normal_vs_aggressive_imu3_best_model.joblib`
- `models/normal_vs_aggressive_imu3_config.json`
- `models/normal_vs_aggressive_imu3_feature_names.json`
- `models/normal_vs_aggressive_imu3_scaler.joblib`
- `models/normal_vs_aggressive_imu3_tabular_scaler.joblib`

## Latest Evaluation Snapshot

From `reports/latest/normal_vs_aggressive_metrics.csv`, final validation for the selected model:

- Accuracy: `0.873`
- Balanced accuracy: `0.749`
- Macro F1: `0.790`
- Aggressive-class F1: `0.658`
- Aggressive precision: `0.929`
- Aggressive recall: `0.510`
- ROC AUC: `0.862`
- PR AUC: `0.751`

The high precision means aggressive predictions are usually reliable, but recall is still the main improvement area. This should be presented as an IMU-based ML prototype, not a production-ready driver safety system.

## Repository Structure

- `aggressive_driving_imu_3axis.ipynb` - main experiment notebook.
- `download_extreme_driving_non_media.py` - Hugging Face non-media metadata downloader.
- `extract_extreme_driving_imu_csv.py` - IMU metadata extraction helper.
- `data.py` and `dataset.py` - dataset loading helpers.
- `generate_report_figures.py` - report figure generation helper.
- `models/` - final model artifact, config, feature names, and scaler artifacts.
- `reports/latest/` - metrics, feature importance, and error cases.
- `DATASET.md` - dataset source and access notes.
- `MODEL_CARD.md` - model summary, features, metrics, and limitations.

## Not Included

Raw Hugging Face dataset files, media files, depth/LiDAR arrays, cache folders, CatBoost logs, generated figures, and training runs are intentionally excluded.
