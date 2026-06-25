# Model Card

## Project Type

Sensor-based machine learning for aggressive driving detection from IMU-style vehicle dynamics.

## Task

Binary classification:

- `normal`
- `aggressive`

The aggressive class is mapped from `Critical_Driving` episodes.

## Inputs

The model uses 2-second windows sampled at 4 Hz.

Input features:

- `yaw_rate`
- `accel_raw_x_g`
- `accel_raw_y_g`

Excluded from model inputs:

- camera images
- videos
- LiDAR
- depth arrays
- GPS velocity and heading fields

## Final Model

- Model: Optuna-tuned XGBoost
- Saved artifact: `models/normal_vs_aggressive_imu3_best_model.joblib`
- Threshold: `0.125`
- Feature config: `models/normal_vs_aggressive_imu3_config.json`

## Evaluation

Final validation metrics:

- Accuracy: `0.873`
- Balanced accuracy: `0.749`
- Macro F1: `0.790`
- Aggressive-class F1: `0.658`
- Aggressive precision: `0.929`
- Aggressive recall: `0.510`
- ROC AUC: `0.862`
- PR AUC: `0.751`

## Interpretation

The model is conservative: when it predicts aggressive driving, precision is high. Recall is lower, meaning some aggressive windows are still missed.

## Limitations

- This is an IMU metadata experiment, not a full driver monitoring production system.
- The model uses only three sensor features.
- Recall for aggressive driving needs improvement before safety-critical use.
- Results depend on the selected Normal_Driving and Critical_Driving subsets from the Hugging Face dataset.
