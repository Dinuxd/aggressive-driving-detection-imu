from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import periodogram
from scipy.stats import kurtosis, skew
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "extreme_driving_non_media"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"
FIGURE_DIR = REPORT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = REPORT_DIR / "normal_vs_aggressive_metrics.csv"
PREDICTIONS_PATH = REPORT_DIR / "normal_vs_aggressive_predictions.csv"
ERROR_CASES_PATH = REPORT_DIR / "normal_vs_aggressive_error_cases.csv"
CONFIG_PATH = MODEL_DIR / "normal_vs_aggressive_imu3_config.json"
FEATURE_NAMES_PATH = MODEL_DIR / "normal_vs_aggressive_imu3_feature_names.json"
BEST_MODEL_PATH = MODEL_DIR / "normal_vs_aggressive_imu3_best_model.joblib"

FEATURES = ["yaw_rate", "accel_raw_x_g", "accel_raw_y_g"]
STATE_INDEX = {"yaw_rate": 1, "accel_raw_x_g": 2, "accel_raw_y_g": 3}
LABEL_MAP = {"Normal_Driving": 0, "Critical_Driving": 1}
LABEL_NAME = {0: "normal", 1: "aggressive"}
SAMPLE_RATE_HZ = 4
PRIMARY_WINDOW_SIZE = 8
PRIMARY_WINDOW_STRIDE = 4
RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 220,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    }
)


def savefig(name: str) -> None:
    path = FIGURE_DIR / name
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"saved {path.relative_to(ROOT)}")


def load_reports() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    metrics = pd.read_csv(METRICS_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    error_cases = pd.read_csv(ERROR_CASES_PATH) if ERROR_CASES_PATH.exists() else pd.DataFrame()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return metrics, predictions, error_cases, config


def final_leaderboard(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.loc[metrics["split"].eq("final_val")]
        .sort_values(["macro_f1", "recall_aggressive", "pr_auc", "roc_auc"], ascending=False)
        .reset_index(drop=True)
    )


def plot_accuracy_macro_f1(metrics: pd.DataFrame) -> None:
    final = final_leaderboard(metrics)
    tune = metrics.loc[metrics["split"].eq("tune"), ["model", "accuracy", "macro_f1"]]
    joined = final[["model", "accuracy", "macro_f1"]].merge(
        tune, on="model", suffixes=("_final", "_tune")
    )
    joined = joined.sort_values("macro_f1_final", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)
    axes[0].barh(joined["model"], joined["accuracy_tune"], color="#7aa6c2", label="tune")
    axes[0].barh(
        joined["model"],
        joined["accuracy_final"],
        color="#1f6f8b",
        alpha=0.78,
        label="final validation",
    )
    axes[0].set_title("Accuracy")
    axes[0].set_xlim(0, 1)
    axes[0].legend(loc="lower right")

    axes[1].barh(joined["model"], joined["macro_f1_tune"], color="#d8a15d", label="tune")
    axes[1].barh(
        joined["model"],
        joined["macro_f1_final"],
        color="#b4522a",
        alpha=0.78,
        label="final validation",
    )
    axes[1].set_title("Macro-F1")
    axes[1].set_xlim(0, 1)
    axes[1].legend(loc="lower right")
    fig.suptitle("Model Accuracy And Macro-F1", y=1.02)
    savefig("01_model_accuracy_macro_f1_tune_vs_final.png")


def plot_aggressive_metrics(metrics: pd.DataFrame) -> None:
    final = final_leaderboard(metrics)
    metric_cols = ["precision_aggressive", "recall_aggressive", "f1_aggressive"]
    long_df = final.melt(id_vars="model", value_vars=metric_cols, var_name="metric", value_name="score")
    names = {
        "precision_aggressive": "precision",
        "recall_aggressive": "recall",
        "f1_aggressive": "F1",
    }
    long_df["metric"] = long_df["metric"].map(names)

    plt.figure(figsize=(13, 8))
    sns.barplot(data=long_df, y="model", x="score", hue="metric", palette=["#2b8cbe", "#f03b20", "#31a354"])
    plt.title("Aggressive Class Metrics On Final Validation")
    plt.xlabel("score")
    plt.ylabel("")
    plt.xlim(0, 1)
    savefig("02_aggressive_precision_recall_f1.png")


def plot_auc_metrics(metrics: pd.DataFrame) -> None:
    final = final_leaderboard(metrics).sort_values("roc_auc", ascending=True)
    plt.figure(figsize=(12, 7))
    plt.barh(final["model"], final["roc_auc"], color="#756bb1", label="ROC-AUC")
    plt.barh(final["model"], final["pr_auc"], color="#31a354", alpha=0.72, label="PR-AUC")
    plt.title("Ranking Metrics On Final Validation")
    plt.xlabel("score")
    plt.ylabel("")
    plt.xlim(0, 1)
    plt.legend(loc="lower right")
    savefig("03_roc_auc_pr_auc_by_model.png")


def plot_best_confusion(predictions: pd.DataFrame, best_model: str) -> None:
    best = predictions.query("model == @best_model and split_eval == 'final_val'")
    cm = confusion_matrix(best["y_true"], best["y_pred"], labels=[0, 1])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    labels = np.array(
        [
            [f"{cm[0, 0]}\n{cm_norm[0, 0]:.1%}", f"{cm[0, 1]}\n{cm_norm[0, 1]:.1%}"],
            [f"{cm[1, 0]}\n{cm_norm[1, 0]:.1%}", f"{cm[1, 1]}\n{cm_norm[1, 1]:.1%}"],
        ]
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["normal", "aggressive"],
        yticklabels=["normal", "aggressive"],
        linewidths=0.5,
        linecolor="white",
    )
    plt.title(f"Confusion Matrix - {best_model}")
    plt.xlabel("predicted")
    plt.ylabel("true")
    savefig("04_best_model_confusion_matrix_final_val.png")


def plot_confusion_top_models(predictions: pd.DataFrame, leaderboard: pd.DataFrame) -> None:
    top_models = leaderboard["model"].head(4).tolist()
    fig, axes = plt.subplots(1, len(top_models), figsize=(16, 4))
    for ax, model_name in zip(axes, top_models):
        pred_df = predictions.query("model == @model_name and split_eval == 'final_val'")
        cm = confusion_matrix(pred_df["y_true"], pred_df["y_pred"], labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            cbar=False,
            ax=ax,
            xticklabels=["normal", "aggr"],
            yticklabels=["normal", "aggr"],
        )
        ax.set_title(model_name)
        ax.set_xlabel("pred")
        ax.set_ylabel("true")
    fig.suptitle("Confusion Matrices For Top Final Models", y=1.05)
    savefig("05_top_model_confusion_matrices.png")


def plot_roc_curves(predictions: pd.DataFrame, leaderboard: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 6))
    for model_name in leaderboard["model"].head(7):
        pred_df = predictions.query("model == @model_name and split_eval == 'final_val'")
        fpr, tpr, _ = roc_curve(pred_df["y_true"], pred_df["y_prob"])
        score = roc_auc_score(pred_df["y_true"], pred_df["y_prob"])
        plt.plot(fpr, tpr, linewidth=2, label=f"{model_name} ({score:.3f})")
    plt.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    plt.title("ROC Curves - Final Validation")
    plt.xlabel("false positive rate")
    plt.ylabel("true positive rate")
    plt.legend(loc="lower right")
    savefig("06_roc_curves_final_val.png")


def plot_pr_curves(predictions: pd.DataFrame, leaderboard: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 6))
    for model_name in leaderboard["model"].head(7):
        pred_df = predictions.query("model == @model_name and split_eval == 'final_val'")
        precision, recall, _ = precision_recall_curve(pred_df["y_true"], pred_df["y_prob"])
        score = average_precision_score(pred_df["y_true"], pred_df["y_prob"])
        plt.plot(recall, precision, linewidth=2, label=f"{model_name} ({score:.3f})")
    plt.title("Precision-Recall Curves - Final Validation")
    plt.xlabel("recall")
    plt.ylabel("precision")
    plt.legend(loc="lower left")
    savefig("07_precision_recall_curves_final_val.png")


def plot_threshold_sweep(predictions: pd.DataFrame, best_model: str, threshold: float) -> None:
    tune = predictions.query("model == @best_model and split_eval == 'tune'")
    rows = []
    for candidate in np.linspace(0.01, 0.99, 199):
        pred = (tune["y_prob"].to_numpy() >= candidate).astype(int)
        rows.append(
            {
                "threshold": candidate,
                "macro_f1": f1_score(tune["y_true"], pred, average="macro", zero_division=0),
                "precision_aggressive": precision_score(tune["y_true"], pred, pos_label=1, zero_division=0),
                "recall_aggressive": recall_score(tune["y_true"], pred, pos_label=1, zero_division=0),
            }
        )
    sweep = pd.DataFrame(rows)
    sweep.to_csv(FIGURE_DIR / "08_best_model_threshold_sweep.csv", index=False)

    plt.figure(figsize=(9, 5))
    plt.plot(sweep["threshold"], sweep["macro_f1"], label="macro-F1", linewidth=2)
    plt.plot(sweep["threshold"], sweep["precision_aggressive"], label="aggressive precision", linewidth=2)
    plt.plot(sweep["threshold"], sweep["recall_aggressive"], label="aggressive recall", linewidth=2)
    plt.axvline(threshold, color="black", linestyle="--", label=f"selected {threshold:.3f}")
    plt.title(f"Threshold Sweep On Tune Split - {best_model}")
    plt.xlabel("probability threshold")
    plt.ylabel("score")
    plt.ylim(0, 1.02)
    plt.legend(loc="best")
    savefig("08_best_model_threshold_sweep.png")


def parse_modeling_frames() -> pd.DataFrame:
    rows = []
    for metadata_path in sorted(DATA_ROOT.rglob("metadata.jsonl")):
        parts = metadata_path.relative_to(DATA_ROOT).parts
        categories = [category for category in LABEL_MAP if category in parts]
        if not categories:
            continue
        category = categories[0]
        category_idx = parts.index(category)
        label = LABEL_MAP[category]
        layout = {
            "split": parts[category_idx - 1] if category_idx > 0 else "unknown",
            "category": category,
            "sub_scene": "/".join(parts[category_idx + 1 : -2]),
            "episode": parts[-2],
            "episode_id": "/".join(parts[:-1]),
            "label": label,
            "label_name": LABEL_NAME[label],
        }
        with metadata_path.open("r", encoding="utf-8") as handle:
            for frame_idx, line in enumerate(handle):
                if not line.strip():
                    continue
                record = json.loads(line)
                state = record.get("state")
                if not isinstance(state, list) or len(state) < 4:
                    continue
                rows.append(
                    {
                        **layout,
                        "frame_idx": frame_idx,
                        "time_s": frame_idx / SAMPLE_RATE_HZ,
                        "yaw_rate": state[STATE_INDEX["yaw_rate"]],
                        "accel_raw_x_g": state[STATE_INDEX["accel_raw_x_g"]],
                        "accel_raw_y_g": state[STATE_INDEX["accel_raw_y_g"]],
                    }
                )
    frame_df = pd.DataFrame(rows).sort_values(["split", "category", "episode_id", "frame_idx"]).reset_index(drop=True)
    for feature in FEATURES:
        frame_df[feature] = pd.to_numeric(frame_df[feature], errors="coerce")
    return frame_df.dropna(subset=FEATURES)


def make_windows(frame_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    windows, labels, meta_rows = [], [], []
    for episode_id, episode_df in frame_df.groupby("episode_id", sort=False):
        episode_df = episode_df.sort_values("frame_idx").reset_index(drop=True)
        values = episode_df[FEATURES].to_numpy(dtype=np.float32)
        if len(values) < PRIMARY_WINDOW_SIZE:
            continue
        label = int(episode_df["label"].iloc[0])
        for start in range(0, len(values) - PRIMARY_WINDOW_SIZE + 1, PRIMARY_WINDOW_STRIDE):
            end = start + PRIMARY_WINDOW_SIZE
            windows.append(values[start:end])
            labels.append(label)
            meta_rows.append(
                {
                    "split": episode_df["split"].iloc[0],
                    "category": episode_df["category"].iloc[0],
                    "sub_scene": episode_df["sub_scene"].iloc[0],
                    "episode_id": episode_id,
                    "label": label,
                    "label_name": episode_df["label_name"].iloc[0],
                    "start_frame": int(episode_df["frame_idx"].iloc[start]),
                    "end_frame": int(episode_df["frame_idx"].iloc[end - 1]),
                }
            )
    meta = pd.DataFrame(meta_rows)
    if not meta.empty:
        meta.insert(0, "window_id", np.arange(len(meta)))
    return np.asarray(windows, dtype=np.float32), np.asarray(labels, dtype=np.int64), meta


def split_windows(X: np.ndarray, y: np.ndarray, meta: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
    train_pool_mask = meta["split"].eq("train").to_numpy()
    final_mask = meta["split"].eq("val").to_numpy()

    X_train_pool = X[train_pool_mask]
    y_train_pool = y[train_pool_mask]
    train_pool_meta = meta.loc[train_pool_mask].reset_index(drop=True)
    X_final = X[final_mask]
    y_final = y[final_mask]
    final_meta = meta.loc[final_mask].reset_index(drop=True)

    episode_labels = train_pool_meta.groupby("episode_id")["label"].first()
    n_splits = min(5, int(episode_labels.value_counts().min()))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    train_idx, tune_idx = next(
        splitter.split(X_train_pool, y_train_pool, groups=train_pool_meta["episode_id"])
    )
    return {
        "train": (
            X_train_pool[train_idx],
            y_train_pool[train_idx],
            train_pool_meta.iloc[train_idx].reset_index(drop=True),
        ),
        "tune": (
            X_train_pool[tune_idx],
            y_train_pool[tune_idx],
            train_pool_meta.iloc[tune_idx].reset_index(drop=True),
        ),
        "final_val": (X_final, y_final, final_meta),
    }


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
            row.update(
                {
                    f"{feature}_mean": float(np.mean(signal)),
                    f"{feature}_std": float(np.std(signal)),
                    f"{feature}_min": float(np.min(signal)),
                    f"{feature}_max": float(np.max(signal)),
                    f"{feature}_ptp": float(np.ptp(signal)),
                    f"{feature}_median": float(np.median(signal)),
                    f"{feature}_rms": float(np.sqrt(np.mean(signal**2))),
                    f"{feature}_abs_mean": float(np.mean(np.abs(signal))),
                    f"{feature}_max_abs": float(np.max(np.abs(signal))),
                    f"{feature}_energy": float(np.mean(signal**2)),
                    f"{feature}_skew": float(skew(signal, bias=False)) if len(signal) > 2 else 0.0,
                    f"{feature}_kurtosis": float(kurtosis(signal, bias=False)) if len(signal) > 3 else 0.0,
                    f"{feature}_diff_mean": float(np.mean(diffs)) if len(diffs) else 0.0,
                    f"{feature}_diff_std": float(np.std(diffs)) if len(diffs) else 0.0,
                    f"{feature}_zero_crossings": float(np.sum(np.diff(np.signbit(signal)) != 0)),
                    f"{feature}_fft_dom_hz": dom_freq,
                    f"{feature}_fft_power": float(np.sum(power[1:])) if len(power) > 1 else 0.0,
                }
            )
        magnitude = np.linalg.norm(window, axis=1)
        row.update(
            {
                "imu_magnitude_mean": float(np.mean(magnitude)),
                "imu_magnitude_std": float(np.std(magnitude)),
                "imu_magnitude_max": float(np.max(magnitude)),
                "imu_magnitude_rms": float(np.sqrt(np.mean(magnitude**2))),
                "corr_yaw_ax": safe_corr(window[:, 0], window[:, 1]),
                "corr_yaw_ay": safe_corr(window[:, 0], window[:, 2]),
                "corr_ax_ay": safe_corr(window[:, 1], window[:, 2]),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def plot_dataset_counts(frame_df: pd.DataFrame, window_meta: pd.DataFrame) -> None:
    frame_counts = (
        frame_df.groupby(["split", "label_name"], as_index=False)
        .agg(frames=("frame_idx", "count"), episodes=("episode_id", "nunique"))
        .sort_values(["split", "label_name"])
    )
    window_counts = (
        window_meta.groupby(["split", "label_name"], as_index=False)
        .agg(windows=("window_id", "count"), episodes=("episode_id", "nunique"))
        .sort_values(["split", "label_name"])
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.barplot(data=frame_counts, x="split", y="frames", hue="label_name", ax=axes[0], palette="Set2")
    axes[0].set_title("Frame Counts")
    sns.barplot(data=window_counts, x="split", y="windows", hue="label_name", ax=axes[1], palette="Set2")
    axes[1].set_title("2 Second Window Counts")
    sns.barplot(data=frame_counts, x="split", y="episodes", hue="label_name", ax=axes[2], palette="Set2")
    axes[2].set_title("Episode Counts")
    for ax in axes:
        ax.set_xlabel("")
    fig.suptitle("Normal Vs Aggressive Data Balance", y=1.05)
    savefig("09_dataset_class_distribution.png")


def plot_raw_feature_distributions(frame_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, feature in zip(axes, FEATURES):
        sns.kdeplot(
            data=frame_df.sample(min(len(frame_df), 8000), random_state=RANDOM_STATE),
            x=feature,
            hue="label_name",
            common_norm=False,
            fill=True,
            alpha=0.28,
            ax=ax,
            palette=["#2b8cbe", "#e6550d"],
        )
        ax.set_title(feature)
    fig.suptitle("Raw IMU Feature Distributions", y=1.05)
    savefig("10_raw_imu_feature_distributions.png")


def best_model_split_metrics(
    split_data: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]], threshold: float
) -> pd.DataFrame:
    model = joblib.load(BEST_MODEL_PATH)
    feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
    rows = []
    all_predictions = []
    for split_name, (X_split, y_split, meta_split) in split_data.items():
        feats = extract_window_features(X_split)[feature_names].to_numpy(np.float32)
        prob = model.predict_proba(feats)[:, 1]
        pred = (prob >= threshold).astype(int)
        rows.append(
            {
                "split": split_name,
                "accuracy": accuracy_score(y_split, pred),
                "balanced_accuracy": balanced_accuracy_score(y_split, pred),
                "macro_f1": f1_score(y_split, pred, average="macro", zero_division=0),
                "precision_aggressive": precision_score(y_split, pred, pos_label=1, zero_division=0),
                "recall_aggressive": recall_score(y_split, pred, pos_label=1, zero_division=0),
                "f1_aggressive": f1_score(y_split, pred, pos_label=1, zero_division=0),
                "roc_auc": roc_auc_score(y_split, prob),
            }
        )
        pred_frame = meta_split.copy()
        pred_frame["split_eval"] = split_name
        pred_frame["y_true"] = y_split
        pred_frame["y_prob"] = prob
        pred_frame["y_pred"] = pred
        all_predictions.append(pred_frame)
    split_metrics = pd.DataFrame(rows)
    split_metrics.to_csv(FIGURE_DIR / "11_best_model_train_tune_final_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        FIGURE_DIR / "11_best_model_train_tune_final_predictions.csv", index=False
    )
    return split_metrics


def plot_best_train_tune_final(split_metrics: pd.DataFrame) -> None:
    order = ["train", "tune", "final_val"]
    long_df = split_metrics.melt(
        id_vars="split",
        value_vars=["accuracy", "balanced_accuracy", "macro_f1", "f1_aggressive", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    long_df["split"] = pd.Categorical(long_df["split"], categories=order, ordered=True)
    long_df = long_df.sort_values("split")
    plt.figure(figsize=(12, 6))
    sns.barplot(data=long_df, x="split", y="score", hue="metric", palette="tab10")
    plt.title("Best Model Metrics Across Train, Tune, And Final Validation")
    plt.xlabel("")
    plt.ylabel("score")
    plt.ylim(0, 1.02)
    plt.legend(loc="lower left", ncol=2)
    savefig("11_best_model_train_tune_final_metrics.png")


def plot_best_confusion_all_splits(split_data: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]], threshold: float) -> None:
    model = joblib.load(BEST_MODEL_PATH)
    feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, split_name in zip(axes, ["train", "tune", "final_val"]):
        X_split, y_split, _ = split_data[split_name]
        feats = extract_window_features(X_split)[feature_names].to_numpy(np.float32)
        prob = model.predict_proba(feats)[:, 1]
        pred = (prob >= threshold).astype(int)
        cm = confusion_matrix(y_split, pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="PuBuGn",
            cbar=False,
            xticklabels=["normal", "aggr"],
            yticklabels=["normal", "aggr"],
            ax=ax,
        )
        ax.set_title(split_name)
        ax.set_xlabel("pred")
        ax.set_ylabel("true")
    fig.suptitle("Best Model Confusion Matrices By Split", y=1.05)
    savefig("12_best_model_confusion_train_tune_final.png")


def plot_feature_importance() -> None:
    model = joblib.load(BEST_MODEL_PATH)
    feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
    if not hasattr(model, "feature_importances_"):
        warnings.warn("Best model has no feature_importances_; skipping feature importance plot.")
        return
    imp = (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(25)
    )
    imp.to_csv(FIGURE_DIR / "13_best_model_feature_importance.csv", index=False)
    plt.figure(figsize=(10, 8))
    sns.barplot(data=imp, y="feature", x="importance", color="#3182bd")
    plt.title("Best Model Feature Importance")
    plt.xlabel("importance")
    plt.ylabel("")
    savefig("13_best_model_feature_importance.png")


def plot_error_analysis(predictions: pd.DataFrame, best_model: str) -> None:
    best = predictions.query("model == @best_model and split_eval == 'final_val'").copy()
    best["error_type"] = np.select(
        [
            (best["y_true"].eq(1) & best["y_pred"].eq(0)),
            (best["y_true"].eq(0) & best["y_pred"].eq(1)),
        ],
        ["false negative", "false positive"],
        default="correct",
    )
    errors = best.loc[best["error_type"].ne("correct")]
    episode_errors = (
        errors.groupby(["episode_id", "error_type"], as_index=False)
        .size()
        .rename(columns={"size": "errors"})
        .sort_values("errors", ascending=False)
        .head(12)
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.countplot(data=best, x="error_type", order=["correct", "false negative", "false positive"], ax=axes[0], palette="Set1")
    axes[0].set_title("Prediction Outcomes")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("windows")
    if not episode_errors.empty:
        sns.barplot(data=episode_errors, y="episode_id", x="errors", hue="error_type", ax=axes[1], palette="Set1")
    axes[1].set_title("Top Error Episodes")
    axes[1].set_xlabel("errors")
    axes[1].set_ylabel("")
    fig.suptitle(f"Error Analysis - {best_model}", y=1.04)
    savefig("14_best_model_error_analysis.png")


def plot_probability_distribution(predictions: pd.DataFrame, best_model: str, threshold: float) -> None:
    best = predictions.query("model == @best_model and split_eval == 'final_val'").copy()
    best["true_label"] = best["y_true"].map(LABEL_NAME)
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=best,
        x="y_prob",
        hue="true_label",
        bins=25,
        stat="density",
        common_norm=False,
        kde=True,
        alpha=0.35,
        palette=["#2b8cbe", "#e6550d"],
    )
    plt.axvline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")
    plt.title(f"Predicted Aggressive Probability - {best_model}")
    plt.xlabel("probability of aggressive")
    plt.legend()
    savefig("15_best_model_probability_distribution.png")


def plot_catboost_training_curve() -> None:
    path = ROOT / "catboost_info" / "learn_error.tsv"
    if not path.exists():
        warnings.warn("No CatBoost training log found.")
        return
    learn = pd.read_csv(path, sep="\t")
    if "Logloss" not in learn.columns:
        warnings.warn("CatBoost log does not contain Logloss.")
        return
    plt.figure(figsize=(9, 5))
    plt.plot(learn["iter"], learn["Logloss"], color="#6a51a3", linewidth=2)
    plt.title("CatBoost Training Logloss")
    plt.xlabel("iteration")
    plt.ylabel("logloss")
    savefig("16_catboost_training_logloss.png")


def plot_model_error_rates(predictions: pd.DataFrame) -> None:
    final = predictions.query("split_eval == 'final_val'").copy()
    summary = (
        final.groupby("model", as_index=False)
        .agg(error_rate=("is_error", "mean"))
        .sort_values("error_rate", ascending=True)
    )
    plt.figure(figsize=(11, 7))
    sns.barplot(data=summary, y="model", x="error_rate", color="#de2d26")
    plt.title("Final Validation Error Rate By Model")
    plt.xlabel("error rate")
    plt.ylabel("")
    plt.xlim(0, max(0.35, float(summary["error_rate"].max()) * 1.1))
    savefig("17_model_error_rate_final_val.png")


def main() -> None:
    metrics, predictions, _error_cases, config = load_reports()
    leaderboard = final_leaderboard(metrics)
    best_model = config.get("best_model", leaderboard.iloc[0]["model"])
    threshold = float(config.get("best_threshold", leaderboard.iloc[0]["threshold"]))

    plot_accuracy_macro_f1(metrics)
    plot_aggressive_metrics(metrics)
    plot_auc_metrics(metrics)
    plot_best_confusion(predictions, best_model)
    plot_confusion_top_models(predictions, leaderboard)
    plot_roc_curves(predictions, leaderboard)
    plot_pr_curves(predictions, leaderboard)
    plot_threshold_sweep(predictions, best_model, threshold)
    plot_model_error_rates(predictions)

    frame_df = parse_modeling_frames()
    X, y, window_meta = make_windows(frame_df)
    split_data = split_windows(X, y, window_meta)
    plot_dataset_counts(frame_df, window_meta)
    plot_raw_feature_distributions(frame_df)
    split_metrics = best_model_split_metrics(split_data, threshold)
    plot_best_train_tune_final(split_metrics)
    plot_best_confusion_all_splits(split_data, threshold)
    plot_feature_importance()
    plot_error_analysis(predictions, best_model)
    plot_probability_distribution(predictions, best_model, threshold)
    plot_catboost_training_curve()

    print(f"\nDone. Figures are in: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
