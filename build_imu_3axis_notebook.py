from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


cells = [
    md(
        """
        # IMU 3-Axis Normal vs Aggressive Driving Classifier

        Binary time-series classification using only `yaw_rate`, `accel_raw_x_g`, and
        `accel_raw_y_g`.

        Labels:
        - `0 = Normal_Driving`
        - `1 = Critical_Driving` / aggressive driving

        The notebook excludes images, video, GPS, speed, action labels, prompts, depth,
        and LiDAR from model inputs.
        """
    ),
    md(
        """
        ## 1. Setup

        The downloader uses `HF_TOKEN` from the environment or an existing
        `huggingface-cli login`. No Hugging Face token is stored here.
        """
    ),
    code(
        r'''
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import importlib.util
import json
import random
import subprocess
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.signal import periodogram
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

PROJECT_ROOT = Path.cwd()
DATA_ROOT = PROJECT_ROOT / "extreme_driving_non_media"
DOWNLOADER_SCRIPT = PROJECT_ROOT / "download_extreme_driving_non_media.py"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
DATA_COMPLETION_MARKER = DATA_ROOT / ".normal_critical_non_media_complete"
for folder in [MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

FEATURES = ["yaw_rate", "accel_raw_x_g", "accel_raw_y_g"]
STATE_INDEX = {"yaw_rate": 1, "accel_raw_x_g": 2, "accel_raw_y_g": 3}
LABEL_MAP = {"Normal_Driving": 0, "Critical_Driving": 1}
LABEL_NAME = {0: "normal", 1: "aggressive"}
EXCLUDED_CATEGORIES = ["Complex_Traffic_Driving", "Low_Light_Driving", "Rain_Driving", "Snow_Driving"]

SAMPLE_RATE_HZ = 4
PRIMARY_WINDOW_SECONDS = 2
PRIMARY_WINDOW_SIZE = PRIMARY_WINDOW_SECONDS * SAMPLE_RATE_HZ
PRIMARY_WINDOW_STRIDE = SAMPLE_RATE_HZ
WINDOW_ABLATIONS_SECONDS = [1, 2, 4]

AUTO_DOWNLOAD_DATA = True
FORCE_METADATA_DOWNLOAD = False
MIN_EPISODES_PER_CLASS = 3
DOWNLOAD_SUBSETS = [
    "train/Normal_Driving",
    "val/Normal_Driving",
    "train/Critical_Driving",
    "val/Critical_Driving",
]

RUN_OPTUNA = True
N_OPTUNA_TRIALS = 20
RUN_DEEP_MODELS = True
MAX_DEEP_EPOCHS = 60
BATCH_SIZE = 32
ROCKET_KERNELS = 512
STRICT_ALL_MODELS_BEAT_DUMMY = False

HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None
HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None
HAS_OPTUNA = importlib.util.find_spec("optuna") is not None
HAS_SKTIME = importlib.util.find_spec("sktime") is not None
HAS_SHAP = importlib.util.find_spec("shap") is not None

try:
    import tensorflow as tf
    HAS_TENSORFLOW = True
except Exception as exc:
    tf = None
    HAS_TENSORFLOW = False
    warnings.warn(f"TensorFlow is installed but cannot be imported, so deep models will be skipped: {exc}")

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 120)
pd.set_option("display.max_colwidth", 140)

print("Project root:", PROJECT_ROOT)
print("Input features:", FEATURES)
print("Optional libraries:", {
    "xgboost": HAS_XGBOOST,
    "lightgbm": HAS_LIGHTGBM,
    "catboost": HAS_CATBOOST,
    "optuna": HAS_OPTUNA,
    "tensorflow": HAS_TENSORFLOW,
    "sktime": HAS_SKTIME,
    "shap": HAS_SHAP,
})
'''
    ),
    md(
        """
        ## 2. Download Or Verify Non-Media Metadata

        If the local folder does not have enough Normal/Critical episodes, this cell
        runs `download_extreme_driving_non_media.py` for the required subsets.
        """
    ),
    code(
        r'''
MEDIA_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".mp4", ".avi", ".mov", ".mkv"}


def metadata_counts_by_category(root: Path) -> pd.DataFrame:
    rows = []
    if not root.exists():
        return pd.DataFrame(columns=["category", "episodes"])
    for metadata_path in root.rglob("metadata.jsonl"):
        parts = metadata_path.relative_to(root).parts
        categories = [category for category in LABEL_MAP if category in parts]
        if categories:
            rows.append({"category": categories[0], "episode_id": "/".join(parts[:-1])})
    if not rows:
        return pd.DataFrame(columns=["category", "episodes"])
    return (
        pd.DataFrame(rows)
        .groupby("category", as_index=False)
        .agg(episodes=("episode_id", "nunique"))
        .sort_values("category")
    )


def enough_metadata(root: Path) -> bool:
    counts = metadata_counts_by_category(root)
    count_map = dict(zip(counts.get("category", []), counts.get("episodes", [])))
    return all(count_map.get(category, 0) >= MIN_EPISODES_PER_CLASS for category in LABEL_MAP)


def ensure_non_media_metadata() -> None:
    print("Existing Normal/Critical metadata episodes:")
    counts = metadata_counts_by_category(DATA_ROOT)
    display(counts if not counts.empty else pd.DataFrame({"category": list(LABEL_MAP), "episodes": [0, 0]}))
    complete = DATA_COMPLETION_MARKER.exists() and enough_metadata(DATA_ROOT)
    if complete and not FORCE_METADATA_DOWNLOAD:
        print("Full selected-subset metadata marker exists. Skipping download.")
        return
    if not AUTO_DOWNLOAD_DATA:
        raise RuntimeError("Not enough metadata and AUTO_DOWNLOAD_DATA=False.")
    if not DOWNLOADER_SCRIPT.exists():
        raise FileNotFoundError(f"Missing downloader: {DOWNLOADER_SCRIPT}")

    command = [sys.executable, str(DOWNLOADER_SCRIPT), "--out", str(DATA_ROOT), "--extract-tars"]
    for subset in DOWNLOAD_SUBSETS:
        command.extend(["--subset", subset])
    print("Running downloader. Auth uses HF_TOKEN or huggingface-cli login; no token is stored in this notebook.")
    print("Command:", " ".join(command))
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Download failed. Accept the dataset terms, then set HF_TOKEN or run `huggingface-cli login`."
        ) from exc
    display(metadata_counts_by_category(DATA_ROOT))
    if not enough_metadata(DATA_ROOT):
        raise RuntimeError("Still not enough Normal/Critical metadata after download.")
    DATA_COMPLETION_MARKER.write_text(
        "Completed selected non-media extraction for train/val Normal_Driving and Critical_Driving.\\n",
        encoding="utf-8",
    )


ensure_non_media_metadata()

media_files = [p for p in DATA_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS]
print("Media files found:", len(media_files))
assert not media_files, "Media files found under the modeling data root."
'''
    ),
    md(
        """
        ## 3. Parse Metadata

        Only `state[1]`, `state[2]`, and `state[3]` are parsed as model features.
        """
    ),
    code(
        r'''
def parse_metadata_layout(metadata_path: Path, root: Path) -> dict[str, str] | None:
    parts = metadata_path.relative_to(root).parts
    categories = [category for category in LABEL_MAP if category in parts]
    if not categories:
        return None
    category = categories[0]
    category_idx = parts.index(category)
    return {
        "split": parts[category_idx - 1] if category_idx > 0 else "unknown",
        "category": category,
        "sub_scene": "/".join(parts[category_idx + 1 : -2]),
        "episode": parts[-2],
        "episode_id": "/".join(parts[:-1]),
    }


def parse_metadata_file(metadata_path: Path, root: Path) -> tuple[list[dict], list[dict]]:
    layout = parse_metadata_layout(metadata_path, root)
    if layout is None:
        return [], []
    label = LABEL_MAP[layout["category"]]
    rows, bad_rows = [], []
    with metadata_path.open("r", encoding="utf-8") as handle:
        for frame_idx, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                bad_rows.append({"path": str(metadata_path), "frame_idx": frame_idx, "reason": f"json_error: {exc}"})
                continue
            state = record.get("state")
            if not isinstance(state, list) or len(state) < 4:
                bad_rows.append({"path": str(metadata_path), "frame_idx": frame_idx, "reason": "missing_or_short_state"})
                continue
            rows.append({
                **layout,
                "frame_idx": frame_idx,
                "time_s": frame_idx / SAMPLE_RATE_HZ,
                "label": label,
                "label_name": LABEL_NAME[label],
                "yaw_rate": state[STATE_INDEX["yaw_rate"]],
                "accel_raw_x_g": state[STATE_INDEX["accel_raw_x_g"]],
                "accel_raw_y_g": state[STATE_INDEX["accel_raw_y_g"]],
            })
    return rows, bad_rows


rows, bad_rows = [], []
for metadata_path in sorted(DATA_ROOT.rglob("metadata.jsonl")):
    parsed_rows, parsed_bad_rows = parse_metadata_file(metadata_path, DATA_ROOT)
    rows.extend(parsed_rows)
    bad_rows.extend(parsed_bad_rows)

df = pd.DataFrame(rows).sort_values(["split", "category", "sub_scene", "episode", "frame_idx"]).reset_index(drop=True)
bad_rows_df = pd.DataFrame(bad_rows)
if df.empty:
    raise ValueError("No Normal_Driving or Critical_Driving rows were parsed.")
for feature in FEATURES:
    df[feature] = pd.to_numeric(df[feature], errors="coerce")

assert set(df["label"].unique()) == {0, 1}, "Both normal and aggressive labels are required."
assert df[FEATURES].notna().all().all(), "IMU feature columns contain missing values."
assert np.isfinite(df[FEATURES].to_numpy(float)).all(), "IMU feature columns contain non-finite values."

print("Rows:", len(df), "Episodes:", df["episode_id"].nunique(), "Bad rows:", len(bad_rows_df))
display(df.head())
'''
    ),
    md("## 4. Dataset Audit And EDA"),
    code(
        r'''
frame_counts = (
    df.groupby(["split", "category", "label_name"], as_index=False)
    .agg(frames=("frame_idx", "count"), episodes=("episode_id", "nunique"))
    .sort_values(["split", "category"])
)
episode_counts = (
    df.groupby(["split", "category", "sub_scene", "episode_id"], as_index=False)
    .agg(frames=("frame_idx", "count"))
    .sort_values(["split", "category", "sub_scene"])
)

display(frame_counts)
display(episode_counts.head(40))
display(df[[*FEATURES, "label"]].isna().sum().to_frame("missing"))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.barplot(data=frame_counts, x="label_name", y="frames", hue="split", ax=axes[0])
axes[0].set_title("Frame counts")
sns.barplot(data=frame_counts, x="label_name", y="episodes", hue="split", ax=axes[1])
axes[1].set_title("Episode counts")
sns.countplot(data=df, x="category", hue="split", ax=axes[2])
axes[2].set_title("Binary categories")
plt.tight_layout()
plt.show()

print("Feature summary by label:")
display(df.groupby("label_name")[FEATURES].describe().T)

fig, axes = plt.subplots(len(FEATURES), 3, figsize=(16, 4 * len(FEATURES)))
for row_idx, feature in enumerate(FEATURES):
    sns.histplot(data=df, x=feature, hue="label_name", stat="density", common_norm=False, bins=50, alpha=0.35, ax=axes[row_idx, 0])
    axes[row_idx, 0].set_title(f"{feature} histogram")
    sns.kdeplot(data=df, x=feature, hue="label_name", common_norm=False, fill=True, alpha=0.25, ax=axes[row_idx, 1])
    axes[row_idx, 1].set_title(f"{feature} KDE")
    sns.violinplot(data=df, x="label_name", y=feature, inner="quartile", ax=axes[row_idx, 2])
    axes[row_idx, 2].set_title(f"{feature} violin")
plt.tight_layout()
plt.show()

sample_pair_df = df.sample(min(len(df), 4000), random_state=RANDOM_STATE)
sns.pairplot(sample_pair_df[[*FEATURES, "label_name"]], hue="label_name", corner=True, plot_kws={"alpha": 0.45, "s": 18})
plt.suptitle("Pairwise IMU feature relationships", y=1.02)
plt.show()

plt.figure(figsize=(5, 4))
sns.heatmap(df[FEATURES].corr(), annot=True, center=0, cmap="vlag", fmt=".2f")
plt.title("Feature correlation")
plt.show()
'''
    ),
    md("## 5. Episode Traces, Rolling Statistics, And Driving Dynamics"),
    code(
        r'''
def plot_episode_trace(frame_df: pd.DataFrame, episode_id: str, title: str) -> None:
    episode_df = frame_df.loc[frame_df["episode_id"].eq(episode_id)].sort_values("frame_idx")
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(14, 7), sharex=True)
    for ax, feature in zip(axes, FEATURES):
        ax.plot(episode_df["time_s"], episode_df[feature], linewidth=1.3)
        ax.set_ylabel(feature)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

for label_value, label_text in LABEL_NAME.items():
    for episode_id in sorted(df.loc[df["label"].eq(label_value), "episode_id"].unique())[:2]:
        plot_episode_trace(df, episode_id, f"{label_text}: {episode_id}")

rolling_parts = []
for episode_id, episode_df in df.groupby("episode_id"):
    episode_df = episode_df.sort_values("frame_idx").copy()
    for feature in FEATURES:
        episode_df[f"{feature}_rolling_rms"] = np.sqrt((episode_df[feature] ** 2).rolling(SAMPLE_RATE_HZ, min_periods=1).mean())
        episode_df[f"{feature}_rolling_mean"] = episode_df[feature].rolling(SAMPLE_RATE_HZ, min_periods=1).mean()
    rolling_parts.append(episode_df)
rolling_df = pd.concat(rolling_parts, ignore_index=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
rolling_sample = rolling_df.sample(min(len(rolling_df), 6000), random_state=RANDOM_STATE)
sns.lineplot(data=rolling_sample, x="time_s", y="yaw_rate_rolling_rms", hue="label_name", estimator="median", errorbar=("pi", 50), ax=axes[0])
axes[0].set_title("Rolling yaw-rate RMS")
sns.lineplot(data=rolling_sample, x="time_s", y="accel_raw_y_g_rolling_rms", hue="label_name", estimator="median", errorbar=("pi", 50), ax=axes[1])
axes[1].set_title("Rolling lateral-acceleration RMS")
plt.tight_layout()
plt.show()

dynamics_df = df.sample(min(len(df), 6000), random_state=RANDOM_STATE).copy()
dynamics_df["imu_magnitude"] = np.linalg.norm(dynamics_df[FEATURES].to_numpy(), axis=1)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.scatterplot(data=dynamics_df, x="accel_raw_x_g", y="yaw_rate", hue="label_name", alpha=0.45, s=22, ax=axes[0])
axes[0].set_title("Yaw rate vs longitudinal acceleration")
sns.scatterplot(data=dynamics_df, x="accel_raw_y_g", y="yaw_rate", hue="label_name", alpha=0.45, s=22, ax=axes[1])
axes[1].set_title("Yaw rate vs lateral acceleration")
sns.kdeplot(data=dynamics_df, x="imu_magnitude", hue="label_name", common_norm=False, fill=True, alpha=0.25, ax=axes[2])
axes[2].set_title("3-axis IMU magnitude")
plt.tight_layout()
plt.show()

peak_df = (
    df.assign(abs_yaw_rate=df["yaw_rate"].abs(), abs_ax=df["accel_raw_x_g"].abs(), abs_ay=df["accel_raw_y_g"].abs())
    .groupby(["label_name", "episode_id"], as_index=False)
    .agg(peak_yaw_rate=("abs_yaw_rate", "max"), peak_accel_x=("abs_ax", "max"), peak_accel_y=("abs_ay", "max"))
)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, feature in zip(axes, ["peak_yaw_rate", "peak_accel_x", "peak_accel_y"]):
    sns.boxplot(data=peak_df, x="label_name", y=feature, ax=ax)
    sns.stripplot(data=peak_df, x="label_name", y=feature, color="black", alpha=0.4, ax=ax)
    ax.set_title(feature)
plt.tight_layout()
plt.show()
'''
    ),
    md("## 6. Windowing, Splitting, Scaling, And Feature Engineering"),
    code(
        r'''
def make_windows(frame_df: pd.DataFrame, window_size: int, stride: int, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    windows, labels, meta_rows = [], [], []
    for episode_id, episode_df in frame_df.groupby("episode_id", sort=False):
        episode_df = episode_df.sort_values("frame_idx").reset_index(drop=True)
        values = episode_df[feature_cols].to_numpy(dtype=np.float32)
        label = int(episode_df["label"].iloc[0])
        if len(values) < window_size:
            continue
        for start in range(0, len(values) - window_size + 1, stride):
            end = start + window_size
            windows.append(values[start:end])
            labels.append(label)
            meta_rows.append({
                "split": episode_df["split"].iloc[0],
                "category": episode_df["category"].iloc[0],
                "sub_scene": episode_df["sub_scene"].iloc[0],
                "episode": episode_df["episode"].iloc[0],
                "episode_id": episode_id,
                "label": label,
                "label_name": episode_df["label_name"].iloc[0],
                "start_frame": int(episode_df["frame_idx"].iloc[start]),
                "end_frame": int(episode_df["frame_idx"].iloc[end - 1]),
                "start_time_s": float(episode_df["time_s"].iloc[start]),
                "end_time_s": float(episode_df["time_s"].iloc[end - 1]),
            })
    X_out = np.asarray(windows, dtype=np.float32)
    y_out = np.asarray(labels, dtype=np.int64)
    meta = pd.DataFrame(meta_rows)
    if not meta.empty:
        meta.insert(0, "window_id", np.arange(len(meta)))
    return X_out, y_out, meta


ablation_counts = []
for seconds in WINDOW_ABLATIONS_SECONDS:
    X_tmp, y_tmp, meta_tmp = make_windows(df, seconds * SAMPLE_RATE_HZ, PRIMARY_WINDOW_STRIDE, FEATURES)
    ablation_counts.append({"window_seconds": seconds, "windows": len(meta_tmp), "normal": int((y_tmp == 0).sum()), "aggressive": int((y_tmp == 1).sum())})
display(pd.DataFrame(ablation_counts))

X, y, window_meta = make_windows(df, PRIMARY_WINDOW_SIZE, PRIMARY_WINDOW_STRIDE, FEATURES)
if len(X) == 0:
    raise ValueError("No windows generated.")
display(window_meta.groupby(["split", "label_name"]).size().to_frame("windows"))

def assert_binary(name: str, labels: np.ndarray) -> None:
    unique = sorted(np.unique(labels).tolist())
    print(f"{name}: {len(labels)} windows, labels={unique}")
    assert unique == [0, 1], f"{name} must contain both classes."

train_pool_mask = window_meta["split"].eq("train").to_numpy()
final_mask = window_meta["split"].eq("val").to_numpy()
X_train_pool, y_train_pool = X[train_pool_mask], y[train_pool_mask]
train_pool_meta = window_meta.loc[train_pool_mask].reset_index(drop=True)
X_final, y_final = X[final_mask], y[final_mask]
final_meta = window_meta.loc[final_mask].reset_index(drop=True)

assert_binary("official train pool", y_train_pool)
assert_binary("official final val", y_final)

episode_labels = train_pool_meta.groupby("episode_id")["label"].first()
min_groups_per_class = int(episode_labels.value_counts().min())
if min_groups_per_class < 2:
    raise ValueError("Need at least two official-train episodes per class. Download more metadata.")
n_splits = min(5, min_groups_per_class)
splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
train_idx, tune_idx = next(splitter.split(X_train_pool, y_train_pool, groups=train_pool_meta["episode_id"]))

X_train, y_train = X_train_pool[train_idx], y_train_pool[train_idx]
train_meta = train_pool_meta.iloc[train_idx].reset_index(drop=True)
X_tune, y_tune = X_train_pool[tune_idx], y_train_pool[tune_idx]
tune_meta = train_pool_meta.iloc[tune_idx].reset_index(drop=True)

for name, labels in [("train", y_train), ("tune", y_tune), ("final_val", y_final)]:
    assert_binary(name, labels)

train_episodes, tune_episodes, final_episodes = set(train_meta["episode_id"]), set(tune_meta["episode_id"]), set(final_meta["episode_id"])
assert train_episodes.isdisjoint(tune_episodes)
assert train_episodes.isdisjoint(final_episodes)
assert tune_episodes.isdisjoint(final_episodes)

display(pd.concat([
    train_meta.assign(model_split="train"),
    tune_meta.assign(model_split="tune"),
    final_meta.assign(model_split="final_val"),
]).groupby(["model_split", "label_name"]).agg(windows=("window_id", "count"), episodes=("episode_id", "nunique")))

sequence_scaler = StandardScaler().fit(X_train.reshape(-1, len(FEATURES)))

def scale_sequence_windows(X_input: np.ndarray) -> np.ndarray:
    shape = X_input.shape
    return sequence_scaler.transform(X_input.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)

X_train_seq, X_tune_seq, X_final_seq = map(scale_sequence_windows, [X_train, X_tune, X_final])
X_train_flat = X_train_seq.reshape(len(X_train_seq), -1)
X_tune_flat = X_tune_seq.reshape(len(X_tune_seq), -1)
X_final_flat = X_final_seq.reshape(len(X_final_seq), -1)

def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

def extract_window_features(X_input: np.ndarray) -> pd.DataFrame:
    rows = []
    for window in X_input:
        row = {}
        for i, feature in enumerate(FEATURES):
            signal = window[:, i].astype(float)
            diffs = np.diff(signal)
            freqs, power = periodogram(signal, fs=SAMPLE_RATE_HZ, scaling="spectrum")
            dom_freq = float(freqs[int(np.argmax(power[1:]) + 1)]) if len(power) > 1 else 0.0
            row.update({
                f"{feature}_mean": float(np.mean(signal)),
                f"{feature}_std": float(np.std(signal)),
                f"{feature}_min": float(np.min(signal)),
                f"{feature}_max": float(np.max(signal)),
                f"{feature}_ptp": float(np.ptp(signal)),
                f"{feature}_median": float(np.median(signal)),
                f"{feature}_rms": float(np.sqrt(np.mean(signal ** 2))),
                f"{feature}_abs_mean": float(np.mean(np.abs(signal))),
                f"{feature}_max_abs": float(np.max(np.abs(signal))),
                f"{feature}_energy": float(np.mean(signal ** 2)),
                f"{feature}_skew": float(skew(signal, bias=False)) if len(signal) > 2 else 0.0,
                f"{feature}_kurtosis": float(kurtosis(signal, bias=False)) if len(signal) > 3 else 0.0,
                f"{feature}_diff_mean": float(np.mean(diffs)) if len(diffs) else 0.0,
                f"{feature}_diff_std": float(np.std(diffs)) if len(diffs) else 0.0,
                f"{feature}_zero_crossings": float(np.sum(np.diff(np.signbit(signal)) != 0)),
                f"{feature}_fft_dom_hz": dom_freq,
                f"{feature}_fft_power": float(np.sum(power[1:])) if len(power) > 1 else 0.0,
            })
        magnitude = np.linalg.norm(window, axis=1)
        row.update({
            "imu_magnitude_mean": float(np.mean(magnitude)),
            "imu_magnitude_std": float(np.std(magnitude)),
            "imu_magnitude_max": float(np.max(magnitude)),
            "imu_magnitude_rms": float(np.sqrt(np.mean(magnitude ** 2))),
            "corr_yaw_ax": safe_corr(window[:, 0], window[:, 1]),
            "corr_yaw_ay": safe_corr(window[:, 0], window[:, 2]),
            "corr_ax_ay": safe_corr(window[:, 1], window[:, 2]),
        })
        rows.append(row)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0.0)

train_features, tune_features, final_features = map(extract_window_features, [X_train, X_tune, X_final])
feature_names = list(train_features.columns)
tabular_scaler = StandardScaler().fit(train_features[feature_names])
X_train_feat_raw = train_features[feature_names].to_numpy(np.float32)
X_tune_feat_raw = tune_features[feature_names].to_numpy(np.float32)
X_final_feat_raw = final_features[feature_names].to_numpy(np.float32)
X_train_feat_scaled = tabular_scaler.transform(train_features[feature_names])
X_tune_feat_scaled = tabular_scaler.transform(tune_features[feature_names])
X_final_feat_scaled = tabular_scaler.transform(final_features[feature_names])

print("Primary sequence shape:", X_train.shape, "Engineered feature shape:", X_train_feat_raw.shape)
'''
    ),
    md("## 7. Time-Series Feature Exploration"),
    code(
        r'''
all_features = pd.concat([train_features, tune_features, final_features], ignore_index=True)
all_meta = pd.concat([
    train_meta.assign(model_split="train"),
    tune_meta.assign(model_split="tune"),
    final_meta.assign(model_split="final_val"),
], ignore_index=True)
all_scaled = tabular_scaler.transform(all_features[feature_names])

pca = PCA(n_components=2, random_state=RANDOM_STATE)
pca_xy = pca.fit_transform(all_scaled)
pca_df = all_meta[["model_split", "label_name", "episode_id"]].copy()
pca_df["pc1"], pca_df["pc2"] = pca_xy[:, 0], pca_xy[:, 1]
plt.figure(figsize=(7, 5))
sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="label_name", style="model_split", alpha=0.75)
plt.title(f"PCA of engineered windows, explained variance={pca.explained_variance_ratio_.sum():.2%}")
plt.tight_layout()
plt.show()

sample_n = min(len(all_scaled), 1200)
idx = np.random.default_rng(RANDOM_STATE).choice(len(all_scaled), size=sample_n, replace=False)
tsne = TSNE(n_components=2, perplexity=min(30, max(5, (sample_n - 1) // 3)), init="pca", learning_rate="auto", random_state=RANDOM_STATE)
tsne_xy = tsne.fit_transform(all_scaled[idx])
tsne_df = all_meta.iloc[idx][["model_split", "label_name"]].copy()
tsne_df["tsne1"], tsne_df["tsne2"] = tsne_xy[:, 0], tsne_xy[:, 1]
plt.figure(figsize=(7, 5))
sns.scatterplot(data=tsne_df, x="tsne1", y="tsne2", hue="label_name", style="model_split", alpha=0.75)
plt.title("t-SNE of engineered windows")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, len(FEATURES), figsize=(16, 4))
for ax, feature_idx in zip(axes, range(len(FEATURES))):
    freqs, power = periodogram(X_train[0, :, feature_idx], fs=SAMPLE_RATE_HZ, scaling="spectrum")
    ax.stem(freqs, power)
    ax.set_title(f"FFT power: {FEATURES[feature_idx]}")
    ax.set_xlabel("Hz")
plt.tight_layout()
plt.show()
'''
    ),
    md("## 8. Modeling Utilities"),
    code(
        r'''
@dataclass
class ModelRecord:
    name: str
    kind: str
    estimator: object
    threshold: float
    notes: str = ""

model_records: list[ModelRecord] = []
metrics_rows: list[dict] = []
prediction_frames: list[pd.DataFrame] = []

def positive_probability(model, X_matrix: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_matrix)[:, 1]
    if hasattr(model, "decision_function"):
        score = model.decision_function(X_matrix)
        return 1.0 / (1.0 + np.exp(-score))
    return np.asarray(model.predict(X_matrix), dtype=float)

def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")

def safe_ap(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")

def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, pd.DataFrame]:
    rows = []
    for threshold in np.linspace(0.05, 0.95, 181):
        pred = (y_prob >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "recall_aggressive": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
            "precision_aggressive": float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
        })
    threshold_df = pd.DataFrame(rows)
    best = threshold_df.sort_values(["macro_f1", "recall_aggressive", "precision_aggressive"], ascending=False).iloc[0]
    return float(best["threshold"]), threshold_df

def metric_row(model_name: str, split_name: str, labels: np.ndarray, probs: np.ndarray, threshold: float, notes: str = "") -> dict:
    pred = (probs >= threshold).astype(int)
    return {
        "model": model_name,
        "split": split_name,
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "f1_aggressive": float(f1_score(labels, pred, pos_label=1, zero_division=0)),
        "precision_aggressive": float(precision_score(labels, pred, pos_label=1, zero_division=0)),
        "recall_aggressive": float(recall_score(labels, pred, pos_label=1, zero_division=0)),
        "roc_auc": safe_auc(labels, probs),
        "pr_auc": safe_ap(labels, probs),
        "brier": float(brier_score_loss(labels, np.clip(probs, 0, 1))),
        "notes": notes,
    }

def append_model_result(name: str, kind: str, estimator: object, tune_prob: np.ndarray, final_prob: np.ndarray, notes: str = "") -> ModelRecord:
    threshold, _ = tune_threshold(y_tune, tune_prob)
    record = ModelRecord(name, kind, estimator, threshold, notes)
    model_records.append(record)
    for split_name, labels, probs, meta in [
        ("tune", y_tune, tune_prob, tune_meta),
        ("final_val", y_final, final_prob, final_meta),
    ]:
        metrics_rows.append(metric_row(name, split_name, labels, probs, threshold, notes))
        pred_df = meta.copy()
        pred_df["eval_index"] = np.arange(len(meta))
        pred_df["model"] = name
        pred_df["split_eval"] = split_name
        pred_df["y_true"] = labels
        pred_df["y_prob"] = probs
        pred_df["y_pred"] = (probs >= threshold).astype(int)
        pred_df["threshold"] = threshold
        pred_df["is_error"] = pred_df["y_true"] != pred_df["y_pred"]
        prediction_frames.append(pred_df)
    print(f"\n{name}")
    print(classification_report(y_final, (final_prob >= threshold).astype(int), target_names=["normal", "aggressive"], zero_division=0))
    return record
'''
    ),
    md("## 9. Baselines, Classical ML, Boosting, ROCKET-Style, And Deep Models"),
    code(
        r'''
# Baselines.
dummy = DummyClassifier(strategy="most_frequent").fit(X_train_feat_scaled, y_train)
append_model_result("Dummy majority", "tabular_scaled", dummy, positive_probability(dummy, X_tune_feat_scaled), positive_probability(dummy, X_final_feat_scaled))

rule_scale = np.nanpercentile(np.abs(X_train.reshape(-1, len(FEATURES))), 95, axis=0)
rule_scale = np.where(rule_scale <= 1e-8, 1.0, rule_scale)
def rule_score(X_raw: np.ndarray) -> np.ndarray:
    return np.max(np.linalg.norm(X_raw / rule_scale, axis=2), axis=1)
rule_train_score = rule_score(X_train)
rule_lo, rule_hi = np.percentile(rule_train_score, [1, 99])
if rule_hi <= rule_lo:
    rule_hi = rule_lo + 1.0
def score_to_unit(score: np.ndarray) -> np.ndarray:
    return np.clip((score - rule_lo) / (rule_hi - rule_lo), 0, 1)
rule_bundle = {"scale": rule_scale, "score_lo": float(rule_lo), "score_hi": float(rule_hi)}
append_model_result("Rule-based IMU threshold", "rule", rule_bundle, score_to_unit(rule_score(X_tune)), score_to_unit(rule_score(X_final)))

# Classical ML.
classical_specs = [
    ("Logistic regression", "tabular_scaled", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE), X_train_feat_scaled, X_tune_feat_scaled, X_final_feat_scaled),
    ("SVM RBF", "tabular_scaled", SVC(C=5.0, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE), X_train_feat_scaled, X_tune_feat_scaled, X_final_feat_scaled),
    ("Random Forest", "tabular_raw", RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1), X_train_feat_raw, X_tune_feat_raw, X_final_feat_raw),
    ("ExtraTrees", "tabular_raw", ExtraTreesClassifier(n_estimators=700, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1), X_train_feat_raw, X_tune_feat_raw, X_final_feat_raw),
]
for name, kind, model, xtr, xtu, xfin in classical_specs:
    model.fit(xtr, y_train)
    append_model_result(name, kind, model, positive_probability(model, xtu), positive_probability(model, xfin))

def class_balance_scale(labels: np.ndarray) -> float:
    pos = max(1, int((labels == 1).sum()))
    neg = max(1, int((labels == 0).sum()))
    return neg / pos

if HAS_XGBOOST:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=350, max_depth=3, learning_rate=0.035, subsample=0.9, colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, scale_pos_weight=class_balance_scale(y_train))
    xgb.fit(X_train_feat_raw, y_train)
    append_model_result("XGBoost", "tabular_raw", xgb, positive_probability(xgb, X_tune_feat_raw), positive_probability(xgb, X_final_feat_raw))

if HAS_LIGHTGBM:
    try:
        from lightgbm import LGBMClassifier
        lgbm = LGBMClassifier(n_estimators=450, num_leaves=15, learning_rate=0.025, subsample=0.9, colsample_bytree=0.9, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        lgbm.fit(X_train_feat_raw, y_train)
        append_model_result("LightGBM", "tabular_raw", lgbm, positive_probability(lgbm, X_tune_feat_raw), positive_probability(lgbm, X_final_feat_raw))
    except Exception as exc:
        warnings.warn(f"LightGBM skipped because training failed: {exc}")

if HAS_CATBOOST:
    try:
        from catboost import CatBoostClassifier
        cat = CatBoostClassifier(iterations=500, depth=4, learning_rate=0.03, loss_function="Logloss", eval_metric="AUC", auto_class_weights="Balanced", random_seed=RANDOM_STATE, verbose=False)
        cat.fit(X_train_feat_raw, y_train)
        append_model_result("CatBoost", "tabular_raw", cat, positive_probability(cat, X_tune_feat_raw), positive_probability(cat, X_final_feat_raw))
    except Exception as exc:
        warnings.warn(f"CatBoost skipped because training failed: {exc}")

if RUN_OPTUNA and HAS_OPTUNA and HAS_XGBOOST:
    import optuna
    from xgboost import XGBClassifier
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 650),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 8.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
        }
        model = XGBClassifier(**params, objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, scale_pos_weight=class_balance_scale(y_train))
        model.fit(X_train_feat_raw, y_train)
        prob = positive_probability(model, X_tune_feat_raw)
        threshold, _ = tune_threshold(y_tune, prob)
        return f1_score(y_tune, (prob >= threshold).astype(int), average="macro", zero_division=0)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    tuned_xgb = XGBClassifier(**study.best_params, objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, scale_pos_weight=class_balance_scale(y_train))
    tuned_xgb.fit(X_train_feat_raw, y_train)
    append_model_result("Optuna XGBoost", "tabular_raw", tuned_xgb, positive_probability(tuned_xgb, X_tune_feat_raw), positive_probability(tuned_xgb, X_final_feat_raw), notes=f"Optuna trials={N_OPTUNA_TRIALS}")

class RandomConv1DTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, n_kernels: int = 512, random_state: int = 42, lengths: tuple[int, ...] = (3, 5, 7)):
        self.n_kernels = n_kernels
        self.random_state = random_state
        self.lengths = lengths
    def fit(self, X_input: np.ndarray, y=None):
        rng = np.random.default_rng(self.random_state)
        _, n_time, n_channels = X_input.shape
        self.kernels_ = []
        for _ in range(self.n_kernels):
            length = int(rng.choice(self.lengths))
            max_dilation = max(1, (n_time - 1) // max(1, length - 1))
            dilation = int(rng.integers(1, max_dilation + 1))
            channels = np.sort(rng.choice(n_channels, size=int(rng.integers(1, n_channels + 1)), replace=False))
            weights = rng.normal(0, 1, size=(len(channels), length)).astype(np.float32)
            weights = weights - weights.mean(axis=1, keepdims=True)
            self.kernels_.append((channels, weights, float(rng.uniform(-1, 1)), dilation))
        return self
    def transform(self, X_input: np.ndarray) -> np.ndarray:
        features = np.zeros((X_input.shape[0], self.n_kernels * 2), dtype=np.float32)
        for row_idx, window in enumerate(X_input):
            out_idx = 0
            for channels, weights, bias, dilation in self.kernels_:
                length = weights.shape[1]
                last_start = window.shape[0] - (length - 1) * dilation
                values = []
                for start in range(max(1, last_start)):
                    acc = bias
                    if last_start > 0:
                        for channel_pos, channel in enumerate(channels):
                            acc += float(np.dot(window[start : start + length * dilation : dilation, channel], weights[channel_pos]))
                    values.append(acc)
                conv = np.asarray(values, dtype=np.float32)
                features[row_idx, out_idx] = float(np.max(conv))
                features[row_idx, out_idx + 1] = float(np.mean(conv > 0))
                out_idx += 2
        return features

rocket = RandomConv1DTransformer(n_kernels=ROCKET_KERNELS, random_state=RANDOM_STATE).fit(X_train_seq)
X_train_rocket, X_tune_rocket, X_final_rocket = rocket.transform(X_train_seq), rocket.transform(X_tune_seq), rocket.transform(X_final_seq)
rocket_scaler = StandardScaler().fit(X_train_rocket)
rocket_clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE).fit(rocket_scaler.transform(X_train_rocket), y_train)
rocket_bundle = {"transformer": rocket, "scaler": rocket_scaler, "classifier": rocket_clf}
append_model_result("ROCKET-style random conv", "rocket", rocket_bundle, positive_probability(rocket_clf, rocket_scaler.transform(X_tune_rocket)), positive_probability(rocket_clf, rocket_scaler.transform(X_final_rocket)))

if HAS_SKTIME:
    try:
        from sktime.transformations.panel.rocket import MiniRocketMultivariate
        mini = MiniRocketMultivariate(num_kernels=10000, random_state=RANDOM_STATE)
        mini.fit(np.transpose(X_train_seq, (0, 2, 1)))
        X_train_mini = mini.transform(np.transpose(X_train_seq, (0, 2, 1)))
        X_tune_mini = mini.transform(np.transpose(X_tune_seq, (0, 2, 1)))
        X_final_mini = mini.transform(np.transpose(X_final_seq, (0, 2, 1)))
        mini_scaler = StandardScaler().fit(X_train_mini)
        mini_clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE).fit(mini_scaler.transform(X_train_mini), y_train)
        mini_bundle = {"transformer": mini, "scaler": mini_scaler, "classifier": mini_clf}
        append_model_result("MiniROCKET multivariate", "minirocket", mini_bundle, positive_probability(mini_clf, mini_scaler.transform(X_tune_mini)), positive_probability(mini_clf, mini_scaler.transform(X_final_mini)))
    except Exception as exc:
        warnings.warn(f"MiniROCKET skipped because it failed: {exc}")
else:
    print("Skipping exact MiniROCKET: sktime is not installed.")

keras_histories = {}
if RUN_DEEP_MODELS and HAS_TENSORFLOW:
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    def compile_model(model):
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="roc_auc"), tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
        return model
    def train_keras(name, builder):
        tf.keras.backend.clear_session()
        model = compile_model(builder((PRIMARY_WINDOW_SIZE, len(FEATURES))))
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_roc_auc", mode="max", patience=8, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5)]
        history = model.fit(X_train_seq, y_train, validation_data=(X_tune_seq, y_tune), epochs=MAX_DEEP_EPOCHS, batch_size=BATCH_SIZE, class_weight=class_weight, callbacks=callbacks, verbose=0)
        keras_histories[name] = history.history
        append_model_result(name, "keras_sequence", model, model.predict(X_tune_seq, verbose=0).ravel(), model.predict(X_final_seq, verbose=0).ravel())
    def conv1d_fcn(shape):
        inp = tf.keras.layers.Input(shape=shape)
        x = tf.keras.layers.Conv1D(64, 5, padding="same")(inp); x = tf.keras.layers.BatchNormalization()(x); x = tf.keras.layers.ReLU()(x); x = tf.keras.layers.Dropout(0.2)(x)
        x = tf.keras.layers.Conv1D(64, 3, padding="same")(x); x = tf.keras.layers.BatchNormalization()(x); x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.GlobalAveragePooling1D()(x); x = tf.keras.layers.Dense(32, activation="relu")(x); x = tf.keras.layers.Dropout(0.25)(x)
        return tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(x), name="conv1d_fcn")
    def inception_block(x, filters=24):
        b1 = tf.keras.layers.Conv1D(filters, 1, padding="same", activation="relu")(x)
        b3 = tf.keras.layers.Conv1D(filters, 3, padding="same", activation="relu")(x)
        b5 = tf.keras.layers.Conv1D(filters, 5, padding="same", activation="relu")(x)
        bp = tf.keras.layers.MaxPooling1D(3, strides=1, padding="same")(x); bp = tf.keras.layers.Conv1D(filters, 1, padding="same", activation="relu")(bp)
        return tf.keras.layers.ReLU()(tf.keras.layers.BatchNormalization()(tf.keras.layers.Concatenate()([b1, b3, b5, bp])))
    def inception_time(shape):
        inp = tf.keras.layers.Input(shape=shape)
        x = inception_block(inp); x = tf.keras.layers.Add()([x, tf.keras.layers.Conv1D(96, 1, padding="same")(inp)])
        x = inception_block(x); x = tf.keras.layers.GlobalAveragePooling1D()(x); x = tf.keras.layers.Dropout(0.25)(x)
        return tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(x), name="inception_time_style")
    def tcn(shape):
        inp = tf.keras.layers.Input(shape=shape); x = tf.keras.layers.Conv1D(48, 1, padding="same")(inp)
        for dilation in [1, 2, 4, 8]:
            residual = x
            x = tf.keras.layers.Conv1D(48, 3, padding="same", dilation_rate=dilation)(x); x = tf.keras.layers.BatchNormalization()(x); x = tf.keras.layers.ReLU()(x); x = tf.keras.layers.Dropout(0.2)(x)
            x = tf.keras.layers.Conv1D(48, 3, padding="same", dilation_rate=dilation)(x); x = tf.keras.layers.BatchNormalization()(x); x = tf.keras.layers.Add()([x, residual]); x = tf.keras.layers.ReLU()(x)
        return tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(tf.keras.layers.GlobalAveragePooling1D()(x)), name="tcn_style")
    def cnn_bigru(shape):
        inp = tf.keras.layers.Input(shape=shape)
        x = tf.keras.layers.Conv1D(48, 3, padding="same", activation="relu")(inp); x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(32))(x); x = tf.keras.layers.Dropout(0.3)(x)
        return tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(x), name="cnn_bigru")
    def transformer(shape):
        inp = tf.keras.layers.Input(shape=shape); x = tf.keras.layers.LayerNormalization()(inp)
        attn = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=16, dropout=0.15)(x, x); x = tf.keras.layers.Add()([inp, attn])
        y = tf.keras.layers.LayerNormalization()(x); y = tf.keras.layers.Dense(64, activation="relu")(y); y = tf.keras.layers.Dropout(0.2)(y); y = tf.keras.layers.Dense(shape[-1])(y)
        x = tf.keras.layers.Add()([x, y]); x = tf.keras.layers.GlobalAveragePooling1D()(x); x = tf.keras.layers.Dense(32, activation="relu")(x); x = tf.keras.layers.Dropout(0.25)(x)
        return tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(x), name="light_transformer")
    for name, builder in [("Conv1D-FCN", conv1d_fcn), ("InceptionTime-style CNN", inception_time), ("TCN-style dilated CNN", tcn), ("CNN-BiGRU", cnn_bigru), ("Lightweight Transformer", transformer)]:
        train_keras(name, builder)
else:
    print("Skipping deep models: TensorFlow unavailable or RUN_DEEP_MODELS=False.")
'''
    ),
    md("## 10. Window-Length Ablation"),
    code(
        r'''
def quick_ablation(seconds: int) -> list[dict]:
    Xw, yw, metaw = make_windows(df, seconds * SAMPLE_RATE_HZ, PRIMARY_WINDOW_STRIDE, FEATURES)
    if len(Xw) == 0:
        return []
    train_mask, final_mask_w = metaw["split"].eq("train").to_numpy(), metaw["split"].eq("val").to_numpy()
    Xpool, ypool, mpool = Xw[train_mask], yw[train_mask], metaw.loc[train_mask].reset_index(drop=True)
    Xfin, yfin = Xw[final_mask_w], yw[final_mask_w]
    labels_by_group = mpool.groupby("episode_id")["label"].first()
    if len(np.unique(yfin)) < 2 or labels_by_group.value_counts().min() < 2:
        return []
    splitter = StratifiedGroupKFold(n_splits=min(5, int(labels_by_group.value_counts().min())), shuffle=True, random_state=RANDOM_STATE)
    tr, tu = next(splitter.split(Xpool, ypool, groups=mpool["episode_id"]))
    ftr, ftu, ffin = extract_window_features(Xpool[tr]), extract_window_features(Xpool[tu]), extract_window_features(Xfin)
    cols = list(ftr.columns)
    scaler = StandardScaler().fit(ftr[cols])
    models = [
        ("Logistic regression", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE), scaler.transform(ftr[cols]), scaler.transform(ftu[cols]), scaler.transform(ffin[cols])),
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1), ftr[cols].to_numpy(), ftu[cols].to_numpy(), ffin[cols].to_numpy()),
    ]
    rows = []
    for model_name, model, xtr, xtu, xfin in models:
        model.fit(xtr, ypool[tr])
        tune_prob = positive_probability(model, xtu)
        threshold, _ = tune_threshold(ypool[tu], tune_prob)
        final_prob = positive_probability(model, xfin)
        final_pred = (final_prob >= threshold).astype(int)
        rows.append({
            "window_seconds": seconds,
            "model": model_name,
            "windows": len(Xw),
            "macro_f1": f1_score(yfin, final_pred, average="macro", zero_division=0),
            "recall_aggressive": recall_score(yfin, final_pred, pos_label=1, zero_division=0),
            "roc_auc": safe_auc(yfin, final_prob),
        })
    return rows

ablation_df = pd.DataFrame([row for seconds in WINDOW_ABLATIONS_SECONDS for row in quick_ablation(seconds)])
if ablation_df.empty:
    warnings.warn("Window ablation could not run because grouped class coverage was insufficient.")
else:
    display(ablation_df.sort_values(["macro_f1", "recall_aggressive"], ascending=False))
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=ablation_df, x="window_seconds", y="macro_f1", hue="model", marker="o")
    plt.title("Window-length ablation: final validation macro-F1")
    plt.tight_layout()
    plt.show()
'''
    ),
    md("## 11. Leaderboard And Evaluation Visualizations"),
    code(
        r'''
metrics_df = pd.DataFrame(metrics_rows)
predictions_df = pd.concat(prediction_frames, ignore_index=True)
metrics_path = REPORT_DIR / "normal_vs_aggressive_metrics.csv"
predictions_path = REPORT_DIR / "normal_vs_aggressive_predictions.csv"
metrics_df.to_csv(metrics_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

leaderboard = (
    metrics_df.loc[metrics_df["split"].eq("final_val")]
    .sort_values(["macro_f1", "recall_aggressive", "pr_auc", "roc_auc"], ascending=False)
    .reset_index(drop=True)
)
display(leaderboard)

plt.figure(figsize=(12, max(4, 0.35 * len(leaderboard))))
sns.barplot(data=leaderboard, y="model", x="macro_f1", hue="recall_aggressive", dodge=False, palette="viridis")
plt.title("Final validation leaderboard")
plt.xlim(0, 1)
plt.tight_layout()
plt.show()

best_row = leaderboard.loc[~leaderboard["model"].eq("Dummy majority")].iloc[0]
best_model_name = best_row["model"]
best_record = next(record for record in model_records if record.name == best_model_name)
print("Selected best model:", best_model_name)
display(best_row.to_frame().T)

def model_final_predictions(name: str) -> pd.DataFrame:
    return predictions_df.query("model == @name and split_eval == 'final_val'")

for model_name in leaderboard["model"].head(4):
    pred_df = model_final_predictions(model_name)
    cm = confusion_matrix(pred_df["y_true"], pred_df["y_pred"], labels=[0, 1])
    plt.figure(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["normal", "aggressive"], yticklabels=["normal", "aggressive"])
    plt.title(f"Confusion matrix: {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(7, 5))
for model_name in leaderboard["model"].head(6):
    pred_df = model_final_predictions(model_name)
    fpr, tpr, _ = roc_curve(pred_df["y_true"], pred_df["y_prob"])
    plt.plot(fpr, tpr, label=f"{model_name} ({roc_auc_score(pred_df['y_true'], pred_df['y_prob']):.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves")
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
for model_name in leaderboard["model"].head(6):
    pred_df = model_final_predictions(model_name)
    precision, recall, _ = precision_recall_curve(pred_df["y_true"], pred_df["y_prob"])
    plt.plot(recall, precision, label=f"{model_name} ({average_precision_score(pred_df['y_true'], pred_df['y_prob']):.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall curves")
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for model_name in leaderboard["model"].head(4):
    pred_df = model_final_predictions(model_name)
    prob_true, prob_pred = calibration_curve(pred_df["y_true"], pred_df["y_prob"], n_bins=min(8, max(3, len(pred_df) // 10)), strategy="quantile")
    axes[0].plot(prob_pred, prob_true, marker="o", label=model_name)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0].set_title("Calibration curve")
axes[0].legend(fontsize=8)

best_tune = predictions_df.query("model == @best_model_name and split_eval == 'tune'")
threshold_rows = []
for threshold in np.linspace(0.05, 0.95, 181):
    pred = (best_tune["y_prob"].to_numpy() >= threshold).astype(int)
    threshold_rows.append({
        "threshold": threshold,
        "macro_f1": f1_score(best_tune["y_true"], pred, average="macro", zero_division=0),
        "precision_aggressive": precision_score(best_tune["y_true"], pred, pos_label=1, zero_division=0),
        "recall_aggressive": recall_score(best_tune["y_true"], pred, pos_label=1, zero_division=0),
    })
threshold_df = pd.DataFrame(threshold_rows)
for metric in ["macro_f1", "precision_aggressive", "recall_aggressive"]:
    axes[1].plot(threshold_df["threshold"], threshold_df[metric], label=metric)
axes[1].axvline(best_record.threshold, color="black", linestyle="--", label=f"selected={best_record.threshold:.2f}")
axes[1].set_title("Threshold tuning")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
'''
    ),
    md("## 12. Error Analysis And Explainability"),
    code(
        r'''
best_predictions = model_final_predictions(best_model_name).copy()
error_cases = best_predictions.loc[best_predictions["is_error"]].copy()
error_cases_path = REPORT_DIR / "normal_vs_aggressive_error_cases.csv"
error_cases.to_csv(error_cases_path, index=False)
print(f"Best model errors: {len(error_cases)} / {len(best_predictions)}")
display(error_cases.head(20))

episode_error_summary = (
    best_predictions.groupby(["label_name", "episode_id"], as_index=False)
    .agg(windows=("window_id", "count"), errors=("is_error", "sum"), mean_aggressive_prob=("y_prob", "mean"))
)
episode_error_summary["error_rate"] = episode_error_summary["errors"] / episode_error_summary["windows"]
display(episode_error_summary.sort_values("error_rate", ascending=False).head(20))

def plot_error_window(row: pd.Series) -> None:
    window = X_final[int(row["eval_index"])]
    time_axis = np.arange(window.shape[0]) / SAMPLE_RATE_HZ
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(12, 6), sharex=True)
    for ax, feature_idx in zip(axes, range(len(FEATURES))):
        ax.plot(time_axis, window[:, feature_idx], marker="o")
        ax.set_ylabel(FEATURES[feature_idx])
    axes[-1].set_xlabel("seconds within window")
    fig.suptitle(f"Error: true={LABEL_NAME[int(row['y_true'])]}, pred={LABEL_NAME[int(row['y_pred'])]}, p_aggressive={row['y_prob']:.3f}\n{row['episode_id']}")
    plt.tight_layout()
    plt.show()

for _, row in error_cases.head(6).iterrows():
    plot_error_window(row)

def importance_frame(model, names: list[str]) -> pd.DataFrame | None:
    if hasattr(model, "feature_importances_"):
        return pd.DataFrame({"feature": names, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
    if hasattr(model, "coef_"):
        return pd.DataFrame({"feature": names, "importance": np.abs(model.coef_).ravel()}).sort_values("importance", ascending=False)
    return None

if best_record.kind in {"tabular_raw", "tabular_scaled"}:
    x_perm = X_final_feat_raw if best_record.kind == "tabular_raw" else X_final_feat_scaled
    imp_df = importance_frame(best_record.estimator, feature_names)
    if imp_df is not None:
        display(imp_df.head(25))
        plt.figure(figsize=(9, 7))
        sns.barplot(data=imp_df.head(20), x="importance", y="feature")
        plt.title(f"Feature importance: {best_model_name}")
        plt.tight_layout()
        plt.show()
    perm = permutation_importance(best_record.estimator, x_perm, y_final, scoring="f1_macro", n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
    perm_df = pd.DataFrame({"feature": feature_names, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std}).sort_values("importance_mean", ascending=False)
    display(perm_df.head(25))
else:
    print("Best model is not a direct tabular estimator; tree/permutation feature importance is skipped.")

if HAS_SHAP and best_record.kind == "tabular_raw":
    try:
        import shap
        explainer = shap.Explainer(best_record.estimator, X_train_feat_raw)
        shap_values = explainer(X_final_feat_raw[: min(500, len(X_final_feat_raw))])
        shap.summary_plot(shap_values, features=X_final_feat_raw[: min(500, len(X_final_feat_raw))], feature_names=feature_names)
    except Exception as exc:
        warnings.warn(f"SHAP failed: {exc}")
else:
    print("Skipping SHAP: package unavailable or best model is not a raw tabular tree model.")
'''
    ),
    md("## 13. Sanity Checks, Save Artifacts, And Reload Test"),
    code(
        r'''
media_files = [p for p in DATA_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS]
assert not media_files
for name, labels in [("train", y_train), ("tune", y_tune), ("final_val", y_final)]:
    assert set(np.unique(labels)) == {0, 1}, f"{name} does not contain both classes"
assert train_episodes.isdisjoint(tune_episodes)
assert train_episodes.isdisjoint(final_episodes)
assert tune_episodes.isdisjoint(final_episodes)
assert np.isfinite(df[FEATURES].to_numpy(float)).all()

dummy_macro = float(leaderboard.loc[leaderboard["model"].eq("Dummy majority"), "macro_f1"].iloc[0])
best_macro = float(best_row["macro_f1"])
assert best_macro > dummy_macro, "Best model did not beat dummy baseline."
underperformers = leaderboard.loc[(~leaderboard["model"].eq("Dummy majority")) & (leaderboard["macro_f1"] <= dummy_macro), ["model", "macro_f1"]]
if len(underperformers):
    if STRICT_ALL_MODELS_BEAT_DUMMY:
        raise AssertionError("Some models did not beat dummy baseline:\n" + underperformers.to_string(index=False))
    warnings.warn("Some trained models did not beat dummy baseline; inspect before reporting them.")
    display(underperformers)

rng = np.random.default_rng(RANDOM_STATE)
shuffle_model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)
shuffle_model.fit(X_train_feat_scaled, rng.permutation(y_train))
shuffle_tune_prob = positive_probability(shuffle_model, X_tune_feat_scaled)
shuffle_threshold, _ = tune_threshold(y_tune, shuffle_tune_prob)
shuffle_final_prob = positive_probability(shuffle_model, X_final_feat_scaled)
shuffle_macro = f1_score(y_final, (shuffle_final_prob >= shuffle_threshold).astype(int), average="macro", zero_division=0)
print(f"Label-shuffle macro-F1: {shuffle_macro:.3f}; best macro-F1: {best_macro:.3f}")
if shuffle_macro >= best_macro:
    warnings.warn("Label-shuffle model matched/exceeded best model; dataset may be too small or unstable.")

def save_best(record: ModelRecord) -> Path:
    base = MODEL_DIR / "normal_vs_aggressive_imu3_best_model"
    if record.kind == "keras_sequence":
        path = base.with_suffix(".keras")
        record.estimator.save(path)
    else:
        path = base.with_suffix(".joblib")
        joblib.dump(record.estimator, path)
    return path

best_model_path = save_best(best_record)
sequence_scaler_path = MODEL_DIR / "normal_vs_aggressive_imu3_scaler.joblib"
tabular_scaler_path = MODEL_DIR / "normal_vs_aggressive_imu3_tabular_scaler.joblib"
feature_names_path = MODEL_DIR / "normal_vs_aggressive_imu3_feature_names.json"
config_path = MODEL_DIR / "normal_vs_aggressive_imu3_config.json"
joblib.dump(sequence_scaler, sequence_scaler_path)
joblib.dump(tabular_scaler, tabular_scaler_path)
feature_names_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
config = {
    "features": FEATURES,
    "state_index": STATE_INDEX,
    "label_map": LABEL_MAP,
    "label_name": LABEL_NAME,
    "excluded_categories": EXCLUDED_CATEGORIES,
    "sample_rate_hz": SAMPLE_RATE_HZ,
    "primary_window_seconds": PRIMARY_WINDOW_SECONDS,
    "primary_window_size": PRIMARY_WINDOW_SIZE,
    "primary_window_stride": PRIMARY_WINDOW_STRIDE,
    "best_model": best_model_name,
    "best_model_kind": best_record.kind,
    "best_model_path": str(best_model_path),
    "best_threshold": best_record.threshold,
    "metrics_path": str(metrics_path),
    "predictions_path": str(predictions_path),
    "error_cases_path": str(error_cases_path),
    "notes": "Inputs are only yaw_rate, accel_raw_x_g, and accel_raw_y_g.",
}
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

def predict_from_record(record: ModelRecord, X_raw: np.ndarray) -> np.ndarray:
    if record.kind == "tabular_scaled":
        feats = extract_window_features(X_raw)[feature_names]
        return positive_probability(record.estimator, tabular_scaler.transform(feats))
    if record.kind == "tabular_raw":
        feats = extract_window_features(X_raw)[feature_names].to_numpy(np.float32)
        return positive_probability(record.estimator, feats)
    if record.kind == "rule":
        return score_to_unit(rule_score(X_raw))
    if record.kind == "rocket":
        rocket_features = record.estimator["transformer"].transform(scale_sequence_windows(X_raw))
        rocket_features = record.estimator["scaler"].transform(rocket_features)
        return positive_probability(record.estimator["classifier"], rocket_features)
    if record.kind == "minirocket":
        seq = np.transpose(scale_sequence_windows(X_raw), (0, 2, 1))
        mini_features = record.estimator["transformer"].transform(seq)
        mini_features = record.estimator["scaler"].transform(mini_features)
        return positive_probability(record.estimator["classifier"], mini_features)
    if record.kind == "keras_sequence":
        return record.estimator.predict(scale_sequence_windows(X_raw), verbose=0).ravel()
    raise ValueError(f"Unsupported model kind: {record.kind}")

sample_window = X_final[:1]
original_prob = predict_from_record(best_record, sample_window)
if best_model_path.suffix == ".joblib":
    loaded_estimator = joblib.load(best_model_path)
else:
    import tensorflow as tf
    loaded_estimator = tf.keras.models.load_model(best_model_path)
loaded_record = ModelRecord(best_record.name, best_record.kind, loaded_estimator, best_record.threshold, best_record.notes)
loaded_prob = predict_from_record(loaded_record, sample_window)
assert np.allclose(original_prob, loaded_prob, atol=1e-5), "Reloaded model differs from original."

print("Saved best model:", best_model_path)
print("Saved metrics:", metrics_path)
print("Saved predictions:", predictions_path)
print("Saved error cases:", error_cases_path)
print("Reload test passed.")
'''
    ),
    md(
        """
        ## References

        - InceptionTime: https://arxiv.org/abs/1909.04939
        - ROCKET: https://huggingface.co/papers/1910.13051
        - MiniROCKET: https://arxiv.org/abs/2012.08791
        - HIVE-COTE 2.0: https://arxiv.org/abs/2104.07551
        """
    ),
]


nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.13.7",
    },
}

out_path = Path("aggressive_driving_imu_3axis.ipynb")
nbf.write(nb, out_path)
print(f"Wrote {out_path} with {len(cells)} cells")
