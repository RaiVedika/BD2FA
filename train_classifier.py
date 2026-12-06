import os
import glob
import time
import urllib.request
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import joblib
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from blink_analysis import (
    EAR_THRESHOLD,
    LEFT_EYE,
    NORMAL_BLINK_DURATION_MAX,
    NORMAL_BLINK_DURATION_MIN,
    NORMAL_BLINK_RATE_MAX,
    NORMAL_BLINK_RATE_MIN,
    RIGHT_EYE,
    analyze_consistency,
    calculate_EAR,
)
from gan_fft_analysis import analyze_frame_fft, analyze_gan_fft
from mouth_analysis import analyze_mouth
from symmetry_analysis import analyze_symmetry
from temporal_analysis import FREEZE_THRESHOLD_PX, analyze_temporal, get_face_width

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REAL_DIR = os.path.join("dataset", "real")
FAKE_DIR = os.path.join("dataset", "fake")
FEATURES_CSV = "features_dataset.csv"
MODEL_OUTPUT_PATH = "bd2fa_model.joblib"
RESULTS_DIR = "benchmark_results"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

# Set to >1 (e.g., 2) ONLY if you need faster extraction; 1 = full frame rate
FRAME_STRIDE = 1

_MODEL_PATH = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def ensure_mediapipe_model():
    if not os.path.exists(_MODEL_PATH):
        print("Downloading MediaPipe face_landmarker.task...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)


def clamp(x: float) -> float:
    return max(0.0, min(float(x), 1.0))


# ---------------------------------------------------------------------------
# MediaPipe Compatibility Wrapper (Worker-Safe)
# ---------------------------------------------------------------------------
def create_face_landmarker():
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        return ("legacy", mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ))
    else:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        base_opts = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base_opts,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return ("tasks", mp_vision.FaceLandmarker.create_from_options(opts))


# ---------------------------------------------------------------------------
# Single-Video Feature Extraction (All 5 Modules + Legacy Baseline Score)
# ---------------------------------------------------------------------------
def extract_video_features(task: tuple[str, int]) -> dict | None:
    video_path, label = task
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    effective_fps = fps / FRAME_STRIDE

    mode, detector = create_face_landmarker()

    ear_values = []
    blink_count = 0
    frame_counter = 0
    blink_timestamps = []
    blink_durations = []

    landmarks_history = []
    fft_history = []
    face_width = None
    frame_idx = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if FRAME_STRIDE > 1 and (frame_idx % FRAME_STRIDE != 0):
                frame_idx += 1
                continue

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if mode == "legacy":
                res = detector.process(rgb)
                face_lms = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
            else:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = detector.detect(mp_img)
                face_lms = res.face_landmarks[0] if res.face_landmarks else None

            ear = ear_values[-1] if ear_values else 0.30

            if face_lms is not None:
                coords = np.array(
                    [(lm.x * w, lm.y * h) for lm in face_lms[:468]],
                    dtype=np.float32,
                )
                landmarks_history.append(coords)

                if face_width is None:
                    face_width = get_face_width(coords)

                lm_tuples = [(int(c[0]), int(c[1])) for c in coords]
                left_ear = calculate_EAR(lm_tuples, LEFT_EYE)
                right_ear = calculate_EAR(lm_tuples, RIGHT_EYE)
                ear = (left_ear + right_ear) / 2.0

                fft_frame = analyze_frame_fft(rgb, coords)
                if fft_frame is not None:
                    fft_history.append(fft_frame)

            ear_values.append(ear)

            if ear < EAR_THRESHOLD:
                frame_counter += 1
            else:
                if frame_counter >= 2:
                    blink_count += 1
                    dur_ms = (frame_counter / effective_fps) * 1000.0
                    blink_durations.append(dur_ms)
                    blink_timestamps.append(frame_idx / fps)
                frame_counter = 0

            frame_idx += 1
    finally:
        cap.release()
        detector.close()

    if len(landmarks_history) < 10:
        return None

    duration_sec = total_frames / fps
    duration_min = max(duration_sec / 60.0, 1e-4)

    # 1. Blink Features
    blink_rate = blink_count / duration_min
    avg_duration_ms = float(np.mean(blink_durations)) if blink_durations else 0.0
    blink_intervals = [
        blink_timestamps[i] - blink_timestamps[i - 1]
        for i in range(1, len(blink_timestamps))
    ]
    consistency = analyze_consistency(blink_intervals)
    raw_blink_cv = consistency.get("cv")
    has_valid_blink_cv = 1 if raw_blink_cv is not None else 0
    blink_cv_val = float(raw_blink_cv) if raw_blink_cv is not None else -1.0

    # Legacy blink risk (for Before-vs-After benchmark)
    blink_score = 0.0
    if blink_rate < NORMAL_BLINK_RATE_MIN:
        blink_score += (NORMAL_BLINK_RATE_MIN - blink_rate) / NORMAL_BLINK_RATE_MIN
    elif blink_rate > NORMAL_BLINK_RATE_MAX:
        blink_score += (blink_rate - NORMAL_BLINK_RATE_MAX) / NORMAL_BLINK_RATE_MAX

    if avg_duration_ms < NORMAL_BLINK_DURATION_MIN:
        blink_score += (NORMAL_BLINK_DURATION_MIN - avg_duration_ms) / NORMAL_BLINK_DURATION_MIN
    elif avg_duration_ms > NORMAL_BLINK_DURATION_MAX:
        blink_score += (avg_duration_ms - NORMAL_BLINK_DURATION_MAX) / NORMAL_BLINK_DURATION_MAX

    if raw_blink_cv is not None:
        if raw_blink_cv < 0.10:
            blink_score += (0.10 - raw_blink_cv) / 0.10
        elif raw_blink_cv > 0.60:
            blink_score += (raw_blink_cv - 0.60) / 0.60
    legacy_blink_risk = clamp(blink_score / 3.0)

    # 2. Temporal Features
    temp_stats = analyze_temporal(landmarks_history, effective_fps, face_width)
    mean_disp = float(temp_stats.get("mean_displacement", 0.0))
    std_disp = float(temp_stats.get("std_displacement", 0.0))
    jump_events = int(temp_stats.get("jump_events", 0))
    jump_score = float(temp_stats.get("jump_score", 0.0))
    freeze_events = int(temp_stats.get("freeze_events", 0))
    freeze_score = float(temp_stats.get("freeze_score", 0.0))
    smooth_violations = int(temp_stats.get("smooth_violations", 0))
    smooth_score = float(temp_stats.get("smooth_score", 0.0))
    jitter_cv = float(temp_stats.get("jitter_cv", 0.0))
    jitter_flag = temp_stats.get("jitter_flag", "NORMAL")

    legacy_temp_score = (jump_score + freeze_score + smooth_score) / 3.0
    if jitter_flag != "NORMAL":
        legacy_temp_score += 0.2
    legacy_temporal_risk = clamp(legacy_temp_score)

    # 3. Symmetry Features
    sym_stats = analyze_symmetry(landmarks_history)
    mean_static = float(sym_stats.get("mean_static", 0.0))
    std_static = float(sym_stats.get("std_static", 0.0))
    cv_static = float(sym_stats.get("cv_static", 0.0))
    static_score = float(sym_stats.get("static_score", 0.0))
    cv_score_sym = float(sym_stats.get("cv_score", 0.0))
    upper_score = float(sym_stats.get("upper_score", 0.0))
    middle_score = float(sym_stats.get("middle_score", 0.0))
    lower_score = float(sym_stats.get("lower_score", 0.0))
    mean_motion = float(sym_stats.get("mean_motion", 0.0))
    motion_score = float(sym_stats.get("motion_score", 0.0))
    regional_combined = float(sym_stats.get("regional_combined", 0.0))

    legacy_symmetry_risk = clamp((static_score + cv_score_sym + motion_score + regional_combined) / 4.0)

    # Legacy Minor Project Rule-Based Composite Score
    legacy_final_score = (
        0.25 * legacy_blink_risk +
        0.40 * legacy_temporal_risk +
        0.35 * legacy_symmetry_risk
    )

    # 4. GAN 2D FFT Features
    fft_stats = analyze_gan_fft(fft_history)

    # 5. Mouth-Jaw & Lip-Motion Features
    mouth_stats = analyze_mouth(landmarks_history, effective_fps)

    return {
        "video_name": os.path.basename(video_path),
        "label": label,
        "duration_sec": round(duration_sec, 3),
        # Blink
        "blink_count": blink_count,
        "blink_rate": round(blink_rate, 4),
        "avg_duration_ms": round(avg_duration_ms, 4),
        "blink_cv": round(blink_cv_val, 4),
        "has_valid_blink_cv": has_valid_blink_cv,
        "ear_mean": round(float(np.mean(ear_values)), 4),
        "ear_std": round(float(np.std(ear_values)), 4),
        # Temporal
        "mean_displacement": round(mean_disp, 4),
        "std_displacement": round(std_disp, 4),
        "jump_events": jump_events,
        "jump_score": round(jump_score, 4),
        "freeze_events": freeze_events,
        "freeze_score": round(freeze_score, 4),
        "smooth_violations": smooth_violations,
        "smooth_score": round(smooth_score, 4),
        "jitter_cv": round(jitter_cv, 4),
        # Symmetry
        "mean_static": round(mean_static, 4),
        "std_static": round(std_static, 4),
        "cv_static": round(cv_static, 4),
        "upper_score": round(upper_score, 4),
        "middle_score": round(middle_score, 4),
        "lower_score": round(lower_score, 4),
        "mean_motion": round(mean_motion, 4),
        "motion_score": round(motion_score, 4),
        # GAN FFT
        "fft_mean_hf_ratio": fft_stats["fft_mean_hf_ratio"],
        "fft_std_hf_ratio": fft_stats["fft_std_hf_ratio"],
        "fft_hf_ratio_cv": fft_stats["fft_hf_ratio_cv"],
        "fft_mean_flatness": fft_stats["fft_mean_flatness"],
        "fft_p90_risk": fft_stats["fft_p90_risk"],
        "fft_risk": fft_stats["fft_risk"],
        # Mouth-Jaw
        "mean_mar": mouth_stats["mean_mar"],
        "std_mar": mouth_stats["std_mar"],
        "mar_cv": mouth_stats["mar_cv"],
        "lip_velocity_cv": mouth_stats["lip_velocity_cv"],
        "lip_accel_norm": mouth_stats["lip_accel_norm"],
        "jaw_lip_corr": mouth_stats["jaw_lip_corr"],
        "mouth_risk": mouth_stats["mouth_risk"],
        # Legacy Baseline (for Before vs. After comparison only — NOT used as ML input!)
        "legacy_blink_risk": round(legacy_blink_risk, 4),
        "legacy_temporal_risk": round(legacy_temporal_risk, 4),
        "legacy_symmetry_risk": round(legacy_symmetry_risk, 4),
        "legacy_final_score": round(legacy_final_score, 4),
    }


def collect_videos() -> list[tuple[str, int]]:
    tasks = []
    for folder, label in [(REAL_DIR, 0), (FAKE_DIR, 1)]:
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Directory not found: {folder}")
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(VIDEO_EXTENSIONS):
                tasks.append((os.path.join(folder, fname), label))
    return tasks


def build_feature_dataset() -> pd.DataFrame:
    if os.path.exists(FEATURES_CSV):
        print(f"Found existing {FEATURES_CSV}. Loading cached features (delete it to re-extract)...")
        return pd.read_csv(FEATURES_CSV)

    ensure_mediapipe_model()
    tasks = collect_videos()
    if not tasks:
        raise RuntimeError(f"No video files found in {REAL_DIR} or {FAKE_DIR}.")

    print(f"Extracting 5-signal features from {len(tasks)} videos across CPU cores...")
    start_t = time.time()
    rows = []
    workers = max(1, (os.cpu_count() or 2) - 1)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(extract_video_features, t): t for t in tasks}
        for idx, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res is not None:
                rows.append(res)
            if idx % 25 == 0 or idx == len(tasks):
                elapsed = time.time() - start_t
                print(f"  [{idx}/{len(tasks)}] videos processed ({len(rows)} valid) — {elapsed:.1f}s")

    df = pd.DataFrame(rows)
    df.to_csv(FEATURES_CSV, index=False)
    print(f"Saved {len(df)} rows to {FEATURES_CSV}.")
    return df


# ---------------------------------------------------------------------------
# Train ML Classifier & Generate "Before vs. After" Benchmark Plots
# ---------------------------------------------------------------------------
def train_and_benchmark(df: pd.DataFrame):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Exclude non-feature metadata and legacy composite columns from ML training
    exclude_cols = {
        "video_name",
        "label",
        "duration_sec",
        "blink_count",
        "jump_events",
        "freeze_events",
        "smooth_violations",
        "legacy_blink_risk",
        "legacy_temporal_risk",
        "legacy_symmetry_risk",
        "legacy_final_score",
 }
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols].fillna(0.0)
    y = df["label"].astype(int)
    legacy_scores = df["legacy_final_score"].values

    X_train, X_test, y_train, y_test, leg_train, leg_test = train_test_split(
        X, y, legacy_scores, test_size=0.20, random_state=42, stratify=y
    )

    # Candidate models (100% CPU-friendly, explainable tree ensembles)
    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name = None
    best_model = None
    best_cv_auc = -1.0

    print("\n--- 5-Fold Cross-Validation (Training Set) ---")
    for name, clf in candidates.items():
        cv_aucs = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc")
        mean_auc = float(np.mean(cv_aucs))
        print(f"  {name}: CV ROC-AUC = {mean_auc:.4f} (+/- {np.std(cv_aucs):.4f})")
        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_name = name
            best_model = clf

    best_model.fit(X_train, y_train)
    ml_probs_test = best_model.predict_proba(X_test)[:, 1]
    ml_preds_test = (ml_probs_test >= 0.50).astype(int)

    # Legacy Rule-Based Predictions on exact same Test Split (threshold >= 0.50)
    leg_preds_test = (leg_test >= 0.50).astype(int)

    # Metrics Table: BEFORE (Legacy Rules) vs AFTER (5-Signal ML)
    comparison_rows = [
        {
            "Model": "BEFORE: Legacy 3-Signal Rule Weights (0.25/0.40/0.35)",
            "Accuracy": round(accuracy_score(y_test, leg_preds_test), 4),
            "Precision": round(precision_score(y_test, leg_preds_test, zero_division=0), 4),
            "Recall": round(recall_score(y_test, leg_preds_test, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, leg_preds_test, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, leg_test), 4),
        },
        {
            "Model": f"AFTER: 5-Signal Hybrid ML ({best_name})",
            "Accuracy": round(accuracy_score(y_test, ml_preds_test), 4),
            "Precision": round(precision_score(y_test, ml_preds_test, zero_division=0), 4),
            "Recall": round(recall_score(y_test, ml_preds_test, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, ml_preds_test, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, ml_probs_test), 4),
        },
    ]
    comp_df = pd.DataFrame(comparison_rows)
    comp_csv_path = os.path.join(RESULTS_DIR, "before_vs_after_metrics.csv")
    comp_df.to_csv(comp_csv_path, index=False)

    print("\n=== BEFORE vs. AFTER TEST BENCHMARK (20% Holdout) ===")
    print(comp_df.to_string(index=False))
    print("\nDetailed Classification Report (AFTER - ML Model):")
    print(classification_report(y_test, ml_preds_test, target_names=["Real (0)", "Deepfake (1)"]))

    # Save trained artifact for Track 3 (app.py)
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "threshold": 0.50,
        "cv_roc_auc": round(best_cv_auc, 4),
        "test_roc_auc": round(roc_auc_score(y_test, ml_probs_test), 4),
    }
    joblib.dump(artifact, MODEL_OUTPUT_PATH)
    print(f"Saved trained model bundle to: {MODEL_OUTPUT_PATH}")

    # -----------------------------------------------------------------------
    # Generate Presentation Charts
    # -----------------------------------------------------------------------
    # 1. Confusion Matrix (Before vs After side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, leg_preds_test), display_labels=["Real", "Fake"]
    ).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("BEFORE: Legacy Rule Weights")

    ConfusionMatrixDisplay(
        confusion_matrix(y_test, ml_preds_test), display_labels=["Real", "Fake"]
    ).plot(ax=axes[1], cmap="Greens", colorbar=False)
    axes[1].set_title(f"AFTER: 5-Signal {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix_comparison.png"), dpi=300)
    plt.close()

    # 2. ROC-AUC Curve Comparison
    fpr_leg, tpr_leg, _ = roc_curve(y_test, leg_test)
    fpr_ml, tpr_ml, _ = roc_curve(y_test, ml_probs_test)

    plt.figure(figsize=(7, 5.5))
    plt.plot(
        fpr_ml, tpr_ml, lw=2.5, color="#10B981",
        label=f"AFTER: 5-Signal {best_name} (AUC = {roc_auc_score(y_test, ml_probs_test):.3f})"
    )
    plt.plot(
        fpr_leg, tpr_leg, lw=2.0, linestyle="--", color="#F59E0B",
        label=f"BEFORE: Legacy Rules (AUC = {roc_auc_score(y_test, leg_test):.3f})"
    )
    plt.plot([0, 1], [0, 1], "k:", lw=1, label="Random Chance (AUC = 0.500)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Before (Rule-Based) vs. After (Multi-Signal ML)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_auc_comparison.png"), dpi=300)
    plt.close()

    # 3. Top 15 Feature Importances (Explainability)
    importances = best_model.feature_importances_
    top_idx = np.argsort(importances)[-15:]
    plt.figure(figsize=(8.5, 5.5))
    plt.barh([feature_cols[i] for i in top_idx], importances[top_idx], color="#3B82F6")
    plt.xlabel("Relative Feature Importance")
    plt.title(f"Top 15 Biometric & Spectral Features ({best_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=300)
    plt.close()

    print(f"Saved presentation charts to ./{RESULTS_DIR}/:")
    print("  - before_vs_after_metrics.csv")
    print("  - confusion_matrix_comparison.png")
    print("  - roc_auc_comparison.png")
    print("  - feature_importance.png")


if __name__ == "__main__":
    dataset_df = build_feature_dataset()
    train_and_benchmark(dataset_df)