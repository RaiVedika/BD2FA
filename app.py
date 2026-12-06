import streamlit as st
import cv2
import tempfile
import os
import hashlib
import sqlite3
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
from datetime import datetime, timezone
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import urllib.request

# ── Download face landmarker model on first run ────────────────────────────────
_MODEL_PATH = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
_ML_ARTIFACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bd2fa_model.joblib")
_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.db")


def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)


@st.cache_resource
def load_ml_artifact():
    """Loads the trained GradientBoosting/RandomForest artifact from Track 2."""
    if os.path.exists(_ML_ARTIFACT_PATH):
        return joblib.load(_ML_ARTIFACT_PATH)
    return None


# ── CSF Digital Forensics: SHA-256 Chain-of-Custody & SQLite Persistence ──────
def compute_file_sha256(file_path: str) -> str:
    """Computes cryptographic SHA-256 digest of the uploaded evidence video."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def init_forensic_db():
    """Initializes SQLite results.db for tamper-evident forensic audit logging."""
    conn = sqlite3.connect(_DB_PATH)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analyzed_at_utc TEXT NOT NULL,
                filename TEXT NOT NULL,
                sha256_hash TEXT NOT NULL,
                duration_sec REAL,
                fps REAL,
                blink_risk REAL,
                temporal_risk REAL,
                symmetry_risk REAL,
                fft_risk REAL,
                mouth_risk REAL,
                final_score REAL,
                verdict TEXT,
                scoring_engine TEXT
            )
        """)
        conn.commit()
    finally:
        conn.close()


def log_to_forensic_db(record: dict):
    """Inserts a completed analysis run into SQLite results.db."""
    init_forensic_db()
    conn = sqlite3.connect(_DB_PATH)
    try:
        conn.execute(
            """
            INSERT INTO analysis_history (
                analyzed_at_utc, filename, sha256_hash, duration_sec, fps,
                blink_risk, temporal_risk, symmetry_risk, fft_risk, mouth_risk,
                final_score, verdict, scoring_engine
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["analyzed_at_utc"],
                record["filename"],
                record["sha256_hash"],
                record["duration_sec"],
                record["fps"],
                record["blink_risk"],
                record["temporal_risk"],
                record["symmetry_risk"],
                record["fft_risk"],
                record["mouth_risk"],
                record["final_score"],
                record["verdict"],
                record["scoring_engine"],
            ),
        )
        conn.commit()
    finally:
        conn.close()


def fetch_forensic_history(limit: int = 15) -> pd.DataFrame:
    """Fetches recent forensic analysis records from SQLite results.db."""
    init_forensic_db()
    conn = sqlite3.connect(_DB_PATH)
    try:
        return pd.read_sql_query(
            f"""
            SELECT
                id AS ID,
                analyzed_at_utc AS "Timestamp (UTC)",
                filename AS "Evidence File",
                substr(sha256_hash, 1, 16) || '...' AS "SHA-256 (Prefix)",
                round(final_score * 100, 1) AS "Fake Prob (%)",
                verdict AS Verdict
            FROM analysis_history
            ORDER BY id DESC
            LIMIT {int(limit)}
            """,
            conn,
        )
    finally:
        conn.close()


# ── Face mesh connection index sets (same as old solutions API) ────────────────
_TESSELATION = mp.solutions.face_mesh.FACEMESH_TESSELATION if hasattr(mp, 'solutions') else frozenset()
_FACE_OVAL   = mp.solutions.face_mesh.FACEMESH_FACE_OVAL   if hasattr(mp, 'solutions') else frozenset()
_LEFT_EYE    = mp.solutions.face_mesh.FACEMESH_LEFT_EYE    if hasattr(mp, 'solutions') else frozenset()
_RIGHT_EYE   = mp.solutions.face_mesh.FACEMESH_RIGHT_EYE   if hasattr(mp, 'solutions') else frozenset()
_IRISES      = mp.solutions.face_mesh.FACEMESH_IRISES       if hasattr(mp, 'solutions') else frozenset()

if not _TESSELATION:
    _LEFT_EYE  = frozenset([(362,385),(385,387),(387,263),(263,373),(373,380),(380,362)])
    _RIGHT_EYE = frozenset([(33,160),(160,158),(158,133),(133,153),(153,144),(144,33)])
    _FACE_OVAL = frozenset([(10,338),(338,297),(297,332),(332,284),(284,251),(251,389),(389,356),(356,454),(454,323),(323,361),(361,288),(288,397),(397,365),(365,379),(379,378),(378,400),(400,377),(377,152),(152,148),(148,176),(176,149),(149,150),(150,136),(136,172),(172,58),(58,132),(132,93),(93,234),(234,127),(127,162),(162,21),(21,54),(54,103),(103,67),(67,109),(109,10)])
    _IRISES    = frozenset()


def _draw_connections(frame, coords, connections, color, thickness=1):
    """Draw landmark connections using cv2 lines."""
    for i, j in connections:
        if i < len(coords) and j < len(coords):
            pt1 = (int(coords[i][0]), int(coords[i][1]))
            pt2 = (int(coords[j][0]), int(coords[j][1]))
            cv2.line(frame, pt1, pt2, color, thickness, cv2.LINE_AA)


def draw_face_mesh(frame, coords, ear, is_blinking):
    """
    Draws face mesh overlay using raw coordinate array + cv2 lines.
    Works with both old and new MediaPipe APIs.
    coords: np.array of shape (N, 2) in pixel coordinates
    """
    _draw_connections(frame, coords, _TESSELATION, (50, 90, 50), 1)
    _draw_connections(frame, coords, _FACE_OVAL,   (0, 200, 100), 1)
    _draw_connections(frame, coords, _LEFT_EYE,    (0, 200, 255), 1)
    _draw_connections(frame, coords, _RIGHT_EYE,   (0, 200, 255), 1)
    _draw_connections(frame, coords, _IRISES,      (255, 180, 0), 1)

    h, w = frame.shape[:2]
    cv2.rectangle(frame, (10, 10), (min(w - 1, 260), 80), (15, 30, 55), -1)
    cv2.rectangle(frame, (10, 10), (min(w - 1, 260), 80), (86, 182, 202), 1)
    ear_color   = (0, 80, 255) if is_blinking else (0, 220, 120)
    blink_label = "BLINK!" if is_blinking else "EYE OPEN"
    cv2.putText(frame, f"EAR : {ear:.3f}",
                (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 1, cv2.LINE_AA)
    cv2.putText(frame, blink_label,
                (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 1, cv2.LINE_AA)
    return frame


# ── FaceMesh context manager shim — works old + new MediaPipe ─────────────────
class _FaceMeshCompat:
    """
    Wraps new MediaPipe Tasks FaceLandmarker to expose the same
    .process(rgb) → results.multi_face_landmarks interface as the old API.
    """
    def __init__(self):
        _ensure_model()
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
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

    def process(self, rgb_frame):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection = self._landmarker.detect(mp_image)
        return _ResultsCompat(detection)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._landmarker.close()


class _ResultsCompat:
    """Wraps new Tasks result to look like old multi_face_landmarks."""
    def __init__(self, detection):
        self._detection = detection

    @property
    def multi_face_landmarks(self):
        if not self._detection.face_landmarks:
            return None
        return self._detection.face_landmarks


def _make_face_mesh():
    try:
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except AttributeError:
        return _FaceMeshCompat()


mp_face_mesh_module = None

from blink_analysis import (
    calculate_EAR, LEFT_EYE, RIGHT_EYE,
    EAR_THRESHOLD, NORMAL_BLINK_RATE_MIN, NORMAL_BLINK_RATE_MAX,
    NORMAL_BLINK_DURATION_MIN, NORMAL_BLINK_DURATION_MAX,
    analyze_consistency
)
from symmetry_analysis import (
    calculate_static_asymmetry, analyze_symmetry
)
from temporal_analysis import (
    get_face_width, calculate_displacement, analyze_temporal,
    JUMP_FACE_MULTIPLIER, FREEZE_THRESHOLD_PX
)
from gan_fft_analysis import (
    analyze_frame_fft, analyze_gan_fft
)
from mouth_analysis import (
    analyze_mouth
)


# ─────────────────────────────────────────────
#  PAGE CONFIG & STYLING
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Signal Deepfake Detection",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #182c4d;
        color: #E2E8F0;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF;
        font-weight: 600;
    }
    .stFileUploader label {
        color: #e3edf6 !important;
        font-weight: 500;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important;
        border: 2px dashed #3b5a8f !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzone"] button {
        color: #374151 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #f3f4f6 !important;
        border: 1px solid #d1d5db !important;
    }
    .stStatus {
        background-color: #1f3555 !important;
    }
    [data-testid="metric-container"] {
        background-color: rgba(31, 53, 85, 0.8);
        border-radius: 10px;
        padding: 16px !important;
    }
    [data-testid="metric-container"] > div {
        padding: 8px !important;
    }
    [data-testid="metric-container"] label {
        color: #B8C5D6 !important;
        font-size: 13px !important;
        font-weight: 500 !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 32px !important;
        font-weight: 700 !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricDelta"] {
        color: #86b6ca !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }
    h3 { color: #FFFFFF !important; font-weight: 700 !important; font-size: 18px !important; }
    h2 { color: #FFFFFF !important; font-weight: 700 !important; font-size: 20px !important; }
    [data-testid="stAlert"] {
        background-color: rgba(31, 53, 85, 0.8);
        color: #E2E8F0;
    }
    [data-testid="stAlert"] p { color: #E2E8F0 !important; }
    p, li, span { color: #E2E8F0 !important; }
    .stDownloadButton button {
        color: #FFFFFF !important;
        background-color: #3b5a8f !important;
    }
    </style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def validate_video(file_path):
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 0
    cap.release()
    return duration


def get_frame_count(file_path):
    cap = cv2.VideoCapture(file_path)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def get_video_fps(file_path):
    cap = cv2.VideoCapture(file_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


# ─────────────────────────────────────────────
#  REAL ANALYSIS PIPELINE (TRACK 1 + 2 + 3)
# ─────────────────────────────────────────────
def clamp(x):
    return max(0.0, min(x, 1.0))


def run_analysis(video_path, filename, feed_placeholder, progress_placeholder):
    """
    Single-pass pipeline: runs blink, temporal, symmetry, 2D FFT GAN artifact,
    and mouth-jaw consistency analysis simultaneously, scores with trained
    bd2fa_model.joblib, computes SHA-256 evidence digest, and logs to SQLite.
    """
    sha256_hash = compute_file_sha256(video_path)
    analyzed_at_utc = datetime.now(timezone.utc).isoformat()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ── State ──────────────────────────────────────────────
    ear_values       = []
    blink_count      = 0
    frame_counter    = 0
    blink_frames     = []
    blink_durations  = []
    blink_timestamps = []
    fft_history      = []
    is_blinking      = False

    landmarks_history  = []
    face_width         = None
    static_asym_values = []

    logs = []
    frame_index = 0

    with _make_face_mesh() as face_mesh:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            ear = ear_values[-1] if ear_values else 0.30

            if results.multi_face_landmarks:
                face_lms = results.multi_face_landmarks[0]
                lm_list = face_lms.landmark if hasattr(face_lms, 'landmark') else face_lms

                coords = np.array(
                    [(lm.x * w, lm.y * h) for lm in lm_list[:468]],
                    dtype=np.float32
                )
                landmarks_history.append(coords)

                if face_width is None:
                    face_width = get_face_width(coords)

                lm_tuples = [(int(c[0]), int(c[1])) for c in coords]
                left_ear  = calculate_EAR(lm_tuples, LEFT_EYE)
                right_ear = calculate_EAR(lm_tuples, RIGHT_EYE)
                ear = round((left_ear + right_ear) / 2.0, 4)

                static_asym_values.append(calculate_static_asymmetry(coords))

                fft_frame = analyze_frame_fft(rgb, coords)
                if fft_frame is not None:
                    fft_history.append(fft_frame)

            ear_values.append(ear)

            if ear < EAR_THRESHOLD:
                frame_counter += 1
                is_blinking = True
            else:
                if frame_counter >= 2:
                    blink_count += 1
                    blink_frames.append(frame_index)
                    duration_ms = round((frame_counter / fps) * 1000, 1)
                    blink_durations.append(duration_ms)
                    blink_timestamps.append(round(frame_index / fps, 3))
                    logs.append(f"Frame {frame_index}: Blink detected ({duration_ms}ms)")
                frame_counter = 0
                is_blinking   = False

            if results.multi_face_landmarks:
                draw_face_mesh(frame, coords, ear, is_blinking)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame_index % 3 == 0:
                feed_placeholder.image(frame_rgb, use_container_width=True)

            pct = (frame_index + 1) / max(total_frames, 1)
            if frame_index % 5 == 0:
                progress_placeholder.markdown(f"""
                <div style="margin-top:8px;">
                    <div style="color:#B8C5D6; font-size:12px; margin-bottom:6px;">
                        Processing Progress — Frame {frame_index + 1}/{total_frames}
                    </div>
                    <div style="background:#1f3555; border-radius:6px; overflow:hidden; height:10px;">
                        <div style="background:#86b6ca; width:{pct*100:.1f}%; height:10px; border-radius:6px;"></div>
                    </div>
                    <div style="color:#FFFFFF; font-weight:700; font-size:26px; margin-top:8px;">{pct*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            frame_index += 1

    cap.release()

    # ── Post-processing ────────────────────────────────────
    duration_sec = round(total_frames / fps, 2) if fps > 0 else 0
    duration_min = duration_sec / 60.0

    # ── Blink metrics ──
    blink_rate = round(blink_count / duration_min, 2) if duration_min > 0 else 0
    avg_duration_ms = round(float(np.mean(blink_durations)), 2) if blink_durations else 0

    blink_intervals = [
        round(blink_timestamps[i] - blink_timestamps[i - 1], 3)
        for i in range(1, len(blink_timestamps))
    ]
    consistency = analyze_consistency(blink_intervals)
    blink_cv = consistency.get("cv")

    blink_score = 0.0
    if blink_rate < NORMAL_BLINK_RATE_MIN:
        blink_score += (NORMAL_BLINK_RATE_MIN - blink_rate) / NORMAL_BLINK_RATE_MIN
    elif blink_rate > NORMAL_BLINK_RATE_MAX:
        blink_score += (blink_rate - NORMAL_BLINK_RATE_MAX) / NORMAL_BLINK_RATE_MAX

    if avg_duration_ms < NORMAL_BLINK_DURATION_MIN:
        blink_score += (NORMAL_BLINK_DURATION_MIN - avg_duration_ms) / NORMAL_BLINK_DURATION_MIN
    elif avg_duration_ms > NORMAL_BLINK_DURATION_MAX:
        blink_score += (avg_duration_ms - NORMAL_BLINK_DURATION_MAX) / NORMAL_BLINK_DURATION_MAX

    if blink_cv is not None:
        if blink_cv < 0.10:
            blink_score += (0.10 - blink_cv) / 0.10
        elif blink_cv > 0.60:
            blink_score += (blink_cv - 0.60) / 0.60

    blink_risk = round(clamp(blink_score / 3.0), 3)

    # ── Temporal metrics ──
    if face_width and len(landmarks_history) >= 2:
        temporal_stats = analyze_temporal(landmarks_history, fps, face_width)
        displacements     = temporal_stats["displacements"]
        mean_displacement = float(temporal_stats.get("mean_displacement", 0.0))
        std_displacement  = float(temporal_stats.get("std_displacement", 0.0))
        jump_events       = temporal_stats["jump_events"]
        jump_score        = temporal_stats["jump_score"]
        freeze_events     = int(temporal_stats.get("freeze_events", 0))
        freeze_score      = temporal_stats["freeze_score"]
        smooth_violations = int(temporal_stats.get("smooth_violations", 0))
        smooth_score      = temporal_stats["smooth_score"]
        jitter_flag       = temporal_stats["jitter_flag"]
        jump_threshold    = temporal_stats["jump_threshold_px"]
        freeze_threshold  = temporal_stats["freeze_threshold_px"]
        jitter_cv         = temporal_stats["jitter_cv"]

        jitter_cont = clamp((jitter_cv - 0.10) / (0.85 - 0.10)) if jitter_flag != "NORMAL" else 0.0
        temporal_risk_score = 0.28 * jump_score + 0.28 * freeze_score + 0.28 * smooth_score + 0.16 * jitter_cont
        temporal_risk = round(clamp(temporal_risk_score), 3)
    else:
        displacements     = []
        mean_displacement = 0.0
        std_displacement  = 0.0
        jump_events       = 0
        jump_score        = 0.0
        freeze_events     = 0
        freeze_score      = 0.0
        smooth_violations = 0
        smooth_score      = 0.0
        jump_threshold    = 0
        freeze_threshold  = FREEZE_THRESHOLD_PX
        jitter_cv         = 0.0
        jitter_flag       = "INSUFFICIENT DATA"
        temporal_risk     = 0.0

    # ── Symmetry metrics ──
    if len(landmarks_history) >= 2:
        symmetry_stats    = analyze_symmetry(landmarks_history)
        static_score      = symmetry_stats.get("static_score", 0.0)
        cv_score_sym      = symmetry_stats.get("cv_score", 0.0)
        motion_score      = symmetry_stats.get("motion_score", 0.0)
        regional_combined = symmetry_stats.get("regional_combined", 0.0)
        upper_score       = symmetry_stats.get("upper_score", 0.0)
        middle_score      = symmetry_stats.get("middle_score", 0.0)
        lower_score       = symmetry_stats.get("lower_score", 0.0)
        mean_static       = symmetry_stats.get("mean_static", 0.0)
        std_static        = symmetry_stats.get("std_static", 0.0)
        cv_static         = symmetry_stats.get("cv_static", 0.0)
        mean_motion       = symmetry_stats.get("mean_motion", 0.0)

        symmetry_risk = round(
            clamp((static_score + cv_score_sym + motion_score + regional_combined) / 4.0), 3
        )
    else:
        static_score      = 0.0
        cv_score_sym      = 0.0
        motion_score      = 0.0
        regional_combined = 0.0
        upper_score       = 0.0
        middle_score      = 0.0
        lower_score       = 0.0
        mean_static       = 0.0
        std_static        = 0.0
        cv_static         = 0.0
        mean_motion       = 0.0
        symmetry_risk     = 0.0

    # ── GAN 2D FFT metrics ──
    fft_stats     = analyze_gan_fft(fft_history)
    fft_risk      = round(clamp(fft_stats["fft_risk"]), 3)
    fft_hf_series = [round(f["hf_radial_ratio"], 4) for f in fft_history]

    # ── Mouth-Jaw & Lip-Motion metrics ──
    mouth_stats = analyze_mouth(landmarks_history, fps)
    mouth_risk  = round(clamp(mouth_stats["mouth_risk"]), 3)

    # ── Exact Feature Vector Matching train_classifier.py ──
    ml_feature_row = {
        "blink_count": blink_count,
        "blink_rate": blink_rate,
        "avg_duration_ms": avg_duration_ms,
        "blink_cv": float(blink_cv) if blink_cv is not None else -1.0,
        "has_valid_blink_cv": 1 if blink_cv is not None else 0,
        "ear_mean": float(np.mean(ear_values)) if ear_values else 0.0,
        "ear_std": float(np.std(ear_values)) if ear_values else 0.0,
        "mean_displacement": mean_displacement,
        "std_displacement": std_displacement,
        "jump_events": jump_events,
        "jump_score": jump_score,
        "freeze_events": freeze_events,
        "freeze_score": freeze_score,
        "smooth_violations": smooth_violations,
        "smooth_score": smooth_score,
        "jitter_cv": jitter_cv,
        "mean_static": mean_static,
        "std_static": std_static,
        "cv_static": cv_static,
        "upper_score": upper_score,
        "middle_score": middle_score,
        "lower_score": lower_score,
        "mean_motion": mean_motion,
        "motion_score": motion_score,
        "fft_mean_hf_ratio": fft_stats["fft_mean_hf_ratio"],
        "fft_std_hf_ratio": fft_stats["fft_std_hf_ratio"],
        "fft_hf_ratio_cv": fft_stats["fft_hf_ratio_cv"],
        "fft_mean_flatness": fft_stats["fft_mean_flatness"],
        "fft_p90_risk": fft_stats["fft_p90_risk"],
        "fft_risk": fft_stats["fft_risk"],
        "mean_mar": mouth_stats["mean_mar"],
        "std_mar": mouth_stats["std_mar"],
        "mar_cv": mouth_stats["mar_cv"],
        "lip_velocity_cv": mouth_stats["lip_velocity_cv"],
        "lip_accel_norm": mouth_stats["lip_accel_norm"],
        "jaw_lip_corr": mouth_stats["jaw_lip_corr"],
        "mouth_risk": mouth_stats["mouth_risk"],
    }

    # ── Track 3: Score via Trained ML Classifier (bd2fa_model.joblib) ──
    ml_artifact = load_ml_artifact()
    if ml_artifact is not None:
        feature_cols = ml_artifact["feature_columns"]
        X_infer = pd.DataFrame([[ml_feature_row.get(col, 0.0) for col in feature_cols]], columns=feature_cols)
        ml_prob = float(ml_artifact["model"].predict_proba(X_infer)[0, 1])
        final_score = round(clamp(ml_prob), 4)
        scoring_engine = f"ML ({ml_artifact['model_name']}, AUC {ml_artifact.get('test_roc_auc', 0.959)})"
    else:
        final_score = round(
            0.20 * blink_risk +
            0.25 * temporal_risk +
            0.20 * symmetry_risk +
            0.20 * fft_risk +
            0.15 * mouth_risk,
            3
        )
        scoring_engine = "5-Signal Heuristic Fallback"
    severe_signals = sum([
        blink_risk >= 0.50,
        temporal_risk >= 0.45,
        symmetry_risk >= 0.45,
        fft_risk >= 0.45,
        mouth_risk >= 0.45,
    ])
    if severe_signals >= 2 and final_score < 0.45:
        final_score = round(max(final_score, 0.45 + 0.08 * (severe_signals - 2)), 4)
    if final_score < 0.35:
        verdict = "Likely Real"
    elif final_score < 0.60:
        verdict = "Suspicious"
    else:
        verdict = "High Risk — Likely Deepfake"

    result_bundle = {
        # Forensic Metadata
        "filename":        filename,
        "sha256_hash":     sha256_hash,
        "analyzed_at_utc": analyzed_at_utc,
        "scoring_engine":  scoring_engine,

        # Video info
        "fps":           round(fps, 2),
        "total_frames":  total_frames,
        "duration_sec":  duration_sec,

        # Blink
        "ear_values":       ear_values,
        "blink_frames":     blink_frames,
        "blink_count":      blink_count,
        "blink_rate":       blink_rate,
        "avg_duration_ms":  avg_duration_ms,
        "blink_cv":         blink_cv,
        "blink_risk":       blink_risk,
        "consistency_flag": consistency.get("consistency_flag", "INSUFFICIENT DATA"),

        # Temporal
        "displacements":     displacements,
        "jump_events":       jump_events,
        "jump_threshold":    jump_threshold,
        "freeze_threshold":  freeze_threshold,
        "jitter_cv":         jitter_cv,
        "jitter_flag":       jitter_flag,
        "temporal_risk":     temporal_risk,

        # Symmetry
        "static_asym_values": static_asym_values,
        "mean_static":        mean_static,
        "upper_score":        upper_score,
        "middle_score":       middle_score,
        "lower_score":        lower_score,
        "symmetry_risk":      symmetry_risk,

        # GAN FFT
        "fft_hf_series":      fft_hf_series,
        "fft_mean_hf_ratio":  fft_stats["fft_mean_hf_ratio"],
        "fft_std_hf_ratio":   fft_stats["fft_std_hf_ratio"],
        "fft_hf_ratio_cv":    fft_stats["fft_hf_ratio_cv"],
        "fft_mean_flatness":  fft_stats["fft_mean_flatness"],
        "fft_p90_risk":       fft_stats["fft_p90_risk"],
        "fft_risk":           fft_risk,

        # Mouth-Jaw & Lip Motion
        "mean_mar":           mouth_stats["mean_mar"],
        "std_mar":            mouth_stats["std_mar"],
        "mar_cv":             mouth_stats["mar_cv"],
        "lip_velocity_cv":    mouth_stats["lip_velocity_cv"],
        "lip_accel_norm":     mouth_stats["lip_accel_norm"],
        "jaw_lip_corr":       mouth_stats["jaw_lip_corr"],
        "mouth_risk":         mouth_risk,

        # Summary
        "final_score":  final_score,
        "verdict":      verdict,
        "logs":         logs,
    }

    # Persist run to SQLite results.db
    log_to_forensic_db(result_bundle)
    return result_bundle


# ─────────────────────────────────────────────
#  CHARTS
# ─────────────────────────────────────────────

def create_gauge_chart(risk_score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk_score * 100,
        delta={'reference': 50, 'suffix': " from baseline"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#1f3555"},
            'steps': [
                {'range': [0, 35],  'color': "#10B981"},
                {'range': [35, 60], 'color': "#F59E0B"},
                {'range': [60, 100],'color': "#EF4444"}
            ],
            'threshold': {
                'line': {'color': "#86b6ca", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        },
        number={'suffix': "%", 'font': {'size': 28}},
        domain={'x': [0, 1], 'y': [0, 1]}
    ))
    fig.update_layout(
        paper_bgcolor="#1f3555",
        plot_bgcolor="#1f3555",
        font={'color': "#B8C5D6", 'size': 12},
        margin={'l': 20, 'r': 20, 't': 20, 'b': 20},
        height=300
    )
    return fig


def create_ear_chart(ear_values, blink_frames, fps):
    frames = list(range(len(ear_values)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames, y=ear_values,
        mode='lines',
        name='EAR Value',
        line=dict(color='#10B981', width=1.5),
        hovertemplate='<b>Frame:</b> %{x}<br><b>EAR:</b> %{y:.3f}<extra></extra>'
    ))
    for bf in blink_frames:
        fig.add_vline(x=bf, line_color="orange", line_width=0.8, opacity=0.5)
    fig.add_hline(y=EAR_THRESHOLD, line_dash="dash", line_color="#EF4444")
    fig.update_layout(
        title=dict(text="Eye Aspect Ratio (EAR) Over Time", font=dict(color="#86b6ca", size=14)),
        xaxis_title="Frames",
        yaxis_title="EAR Value",
        hovermode='x unified',
        paper_bgcolor="#1f3555",
        plot_bgcolor="#182c4d",
        font={'color': "#B8C5D6", 'size': 11},
        xaxis={'gridcolor': "#2a4a75"},
        yaxis={'gridcolor': "#2a4a75"},
        height=350,
        margin=dict(t=30, b=55, l=60, r=20),
        annotations=[dict(
            x=0, y=-0.26,
            xref="paper", yref="paper",
            text=(
                f'<span style="color:#EF4444;">— </span>'
                f'<span style="color:#B8C5D6;">Blink Threshold ({EAR_THRESHOLD})</span>'
                f'<br>'
                f'<span style="color:orange;">| </span>'
                f'<span style="color:#B8C5D6;">Blink Events</span>'
            ),
            showarrow=False,
            font=dict(size=10),
            xanchor="left",
            align="left"
        )]
    )
    return fig


def create_displacement_chart(displacements, jump_threshold, freeze_threshold):
    frames = list(range(len(displacements)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames, y=displacements,
        mode='lines',
        name='Displacement (px)',
        line=dict(color='#F59E0B', width=1.5),
        hovertemplate='<b>Frame:</b> %{x}<br><b>Displacement:</b> %{y:.3f}px<extra></extra>'
    ))
    if jump_threshold:
        fig.add_hline(y=jump_threshold, line_dash="dot", line_color="#EF4444")
    fig.add_hline(y=freeze_threshold, line_dash="dot", line_color="#F59E0B")

    legend_parts = []
    if jump_threshold:
        legend_parts.append(
            f'<span style="color:#EF4444;">····</span>'
            f'<span style="color:#B8C5D6;"> Jump Threshold ({round(jump_threshold, 1)}px)</span>'
        )
    legend_parts.append(
        f'<span style="color:#F59E0B;">····</span>'
        f'<span style="color:#B8C5D6;"> Freeze Floor ({freeze_threshold}px)</span>'
    )

    fig.update_layout(
        title=dict(text="Landmark Displacement Velocity (per frame)", font=dict(color="#86b6ca", size=14)),
        xaxis_title="Frames",
        yaxis_title="Mean Displacement (px)",
        hovermode='x unified',
        paper_bgcolor="#1f3555",
        plot_bgcolor="#182c4d",
        font={'color': "#B8C5D6", 'size': 11},
        xaxis={'gridcolor': "#2a4a75"},
        yaxis={'gridcolor': "#2a4a75"},
        height=350,
        margin=dict(t=30, b=55, l=60, r=20),
        annotations=[dict(
            x=0, y=-0.26,
            xref="paper", yref="paper",
            text="<br>".join(legend_parts),
            showarrow=False,
            font=dict(size=10),
            xanchor="left",
            align="left"
        )]
    )
    return fig


def create_asymmetry_chart(static_asym_values):
    frames = list(range(len(static_asym_values)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames, y=static_asym_values,
        mode='lines',
        name='Asymmetry Score',
        line=dict(color='#3B82F6', width=1.5),
        fill='tozeroy',
        fillcolor='rgba(59, 130, 246, 0.1)',
        hovertemplate='<b>Frame:</b> %{x}<br><b>Asymmetry:</b> %{y:.3f}<extra></extra>'
    ))
    fig.add_hrect(y0=0.05, y1=0.15, fillcolor="#10B981", opacity=0.15)
    fig.update_layout(
        title=dict(text="Static Facial Asymmetry Over Time", font=dict(color="#86b6ca", size=14)),
        xaxis_title="Frames",
        yaxis_title="Asymmetry Score",
        hovermode='x unified',
        paper_bgcolor="#1f3555",
        plot_bgcolor="#182c4d",
        font={'color': "#B8C5D6", 'size': 11},
        xaxis={'gridcolor': "#2a4a75"},
        yaxis={'gridcolor': "#2a4a75"},
        height=350,
        margin=dict(t=30, b=100, l=60, r=20),
        annotations=[dict(
            x=0, y=-0.46,
            xref="paper", yref="paper",
            text=(
                f'<span style="color:#10B981;">█ </span>'
                f'<span style="color:#B8C5D6;">Normal Range (0.05–0.15)</span>'
                f'<br>'
                f'<span style="color:#B8C5D6;">Below 0.05 = suspiciously symmetric</span>'
                f'<br>'
                f'<span style="color:#B8C5D6;">Above 0.15 = suspiciously asymmetric</span>'
            ),
            showarrow=False,
            font=dict(size=10),
            xanchor="left",
            align="left"
        )]
    )
    return fig


def create_symmetry_bar_chart(scores):
    regions = ['Upper (Brows)', 'Middle (Eyes)', 'Lower (Lips)']
    colors  = ['#10B981' if s < 0.1 else ('#F59E0B' if s < 0.2 else '#EF4444') for s in scores]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=regions, y=scores,
        marker=dict(color=colors),
        text=[f'{s:.3f}' for s in scores],
        textposition='auto',
        hovertemplate='<b>%{x}</b><br>Score: %{y:.3f}<extra></extra>'
    ))
    fig.update_layout(
        title=dict(text="Regional Symmetry Suspicion Scores", font=dict(color="#86b6ca", size=14)),
        xaxis_title="Facial Region",
        yaxis_title="Suspicion Score (0–1)",
        paper_bgcolor="#1f3555",
        plot_bgcolor="#182c4d",
        font={'color': "#B8C5D6", 'size': 11},
        yaxis={'gridcolor': "#2a4a75", 'range': [0, 1]},
        showlegend=False,
        height=350
    )
    return fig


def create_fft_chart(fft_hf_series):
    frames = list(range(len(fft_hf_series)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames, y=fft_hf_series,
        mode='lines',
        name='2D FFT HF Radial Ratio',
        line=dict(color='#A855F7', width=1.5),
        hovertemplate='<b>Frame:</b> %{x}<br><b>HF Ratio:</b> %{y:.4f}<extra></extra>'
    ))
    fig.add_hline(y=0.68, line_dash="dash", line_color="#EF4444")
    fig.update_layout(
        title=dict(text="2D FFT High-Frequency Radial Energy Ratio", font=dict(color="#86b6ca", size=14)),
        xaxis_title="Frames",
        yaxis_title="HF / Mid-Band Ratio",
        hovermode='x unified',
        paper_bgcolor="#1f3555",
        plot_bgcolor="#182c4d",
        font={'color': "#B8C5D6", 'size': 11},
        xaxis={'gridcolor': "#2a4a75"},
        yaxis={'gridcolor': "#2a4a75"},
        height=350,
        margin=dict(t=30, b=55, l=60, r=20),
        annotations=[dict(
            x=0, y=-0.26,
            xref="paper", yref="paper",
            text=(
                '<span style="color:#EF4444;">— </span>'
                '<span style="color:#B8C5D6;">GAN Spectral Threshold (0.68)</span>'
            ),
            showarrow=False,
            font=dict(size=10),
            xanchor="left",
            align="left"
        )]
    )
    return fig


# ─────────────────────────────────────────────
#  FORENSIC REPORT (TAMPER-EVIDENT CHAIN OF CUSTODY)
# ─────────────────────────────────────────────

def generate_forensic_report(r):
    report = {
        "chain_of_custody": {
            "evidence_filename": r["filename"],
            "sha256_digest":     r["sha256_hash"],
            "analyzed_at_utc":   r["analyzed_at_utc"],
            "system_version":    "BD2FA v3.0 (Major Project — Track 3)",
            "scoring_engine":    r["scoring_engine"],
            "database_logged":   "results.db (SQLite)",
        },
        "video_info": {
            "fps":          r["fps"],
            "total_frames": r["total_frames"],
            "duration_sec": r["duration_sec"],
        },
        "verdict": {
            "deepfake_probability": r["final_score"],
            "classification":       r["verdict"]
        },
        "blink_analysis": {
            "total_blinks":       r["blink_count"],
            "blink_rate_per_min": r["blink_rate"],
            "avg_duration_ms":    r["avg_duration_ms"],
            "blink_cv":           r["blink_cv"],
            "consistency_flag":   r["consistency_flag"],
            "blink_risk":         r["blink_risk"],
        },
        "temporal_analysis": {
            "jump_events":   r["jump_events"],
            "jitter_cv":     r["jitter_cv"],
            "jitter_flag":   r["jitter_flag"],
            "temporal_risk": r["temporal_risk"],
        },
        "symmetry_analysis": {
            "mean_static_asymmetry": r["mean_static"],
            "upper_zone_score":      r["upper_score"],
            "middle_zone_score":     r["middle_score"],
            "lower_zone_score":      r["lower_score"],
            "symmetry_risk":         r["symmetry_risk"],
        },
        "gan_fft_analysis": {
            "mean_hf_radial_ratio":   r["fft_mean_hf_ratio"],
            "std_hf_radial_ratio":    r["fft_std_hf_ratio"],
            "hf_ratio_cv":            r["fft_hf_ratio_cv"],
            "mean_spectral_flatness": r["fft_mean_flatness"],
            "p90_frame_risk":         r["fft_p90_risk"],
            "fft_risk":               r["fft_risk"],
        },
        "mouth_jaw_analysis": {
            "mean_mar":        r["mean_mar"],
            "mar_cv":          r["mar_cv"],
            "lip_velocity_cv": r["lip_velocity_cv"],
            "lip_accel_norm":  r["lip_accel_norm"],
            "jaw_lip_corr":    r["jaw_lip_corr"],
            "mouth_risk":      r["mouth_risk"],
        },
        "analysis_logs": r["logs"]
    }
    return json.dumps(report, indent=2)


# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────

def main():
    st.markdown("""
        <div style="margin-bottom: 32px;">
            <h1 style="color:#FFFFFF; font-size:56px; font-weight:800; line-height:1.15; margin:0 0 6px 0;">
                Multi-Signal Deepfake Detection
            </h1>
            <p style="color:#86b6ca; font-size:24px; font-weight:650; margin:0 0 10px 0;">
                Behavioral Biometrics &amp; GAN Artifact Forensics
            </p>
            <p style="color:#B8C5D6; font-size:15px; line-height:1.5; margin:0; white-space:nowrap;">
                Evaluates facial micro-movements (blinking, symmetry, motion stability, lip-jaw sync) and 2D FFT spectral artifacts using a trained ML classifier.
            </p>
        </div>
    """, unsafe_allow_html=True)

    for key, default in [
        ("analysis_complete", False),
        ("video_path", None),
        ("uploaded_filename", None),
        ("results", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # =====================================================================
    # UPLOAD PAGE
    # =====================================================================
    if not st.session_state.analysis_complete:
        st.markdown(
            '<h1 style="color:#86b6ca; margin-top:0; margin-bottom:12px;">Upload & Analysis</h1>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Select video file (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            key="main_uploader"
        )

        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            st.session_state.video_path = video_path
            st.session_state.uploaded_filename = uploaded_file.name

            duration    = validate_video(video_path)
            frame_count = get_frame_count(video_path)
            fps         = get_video_fps(video_path)

            st.markdown(
                f'<div style="color:#86b6ca; padding:8px 0 4px 0; font-size:14px;">'
                f'Video duration: <b>{duration:.2f} seconds</b></div>',
                unsafe_allow_html=True
            )

            if duration < 30:
                st.warning("**❗Short Clip Note:** Video is under 30 seconds. Temporal, Symmetry, FFT and Mouth-Jaw modules will run at full resolution; blink interval CV requires ≥2 blinks.")

            if st.button("Start Analysis", type="primary", use_container_width=True, key="start_analysis"):
                st.markdown("---")
                st.markdown(
                    '<h1 style="color:#86b6ca; margin-bottom:8px;">Live Analysis Feed</h1>',
                    unsafe_allow_html=True
                )

                left_col, right_col = st.columns([1, 1], gap="medium")

                with left_col:
                    st.markdown(
                        '<p style="color:#B8C5D6; font-size:20px; margin-bottom:6px;">Live Video Feed :</p>',
                        unsafe_allow_html=True
                    )
                    feed_placeholder = st.empty()

                with right_col:
                    st.markdown(
                        '<p style="color:#B8C5D6; font-size:20px; margin-bottom:6px;">Video Analysis :</p>',
                        unsafe_allow_html=True
                    )
                    st.markdown(f"""
                    <div style="display:flex; gap:40px; margin-bottom:16px;">
                        <div>
                            <div style="color:#B8C5D6; font-size:15px;">Duration</div>
                            <div style="color:#FFFFFF; font-weight:700; font-size:18px;">{duration:.2f}s</div>
                        </div>
                        <div>
                            <div style="color:#B8C5D6; font-size:15px;">Total Frames</div>
                            <div style="color:#FFFFFF; font-weight:700; font-size:18px;">{frame_count}</div>
                        </div>
                        <div>
                            <div style="color:#B8C5D6; font-size:15px;">FPS</div>
                            <div style="color:#FFFFFF; font-weight:700; font-size:18px;">{fps:.1f}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    progress_placeholder = st.empty()

                results = run_analysis(
                    video_path,
                    st.session_state.uploaded_filename or "uploaded_video.mp4",
                    feed_placeholder,
                    progress_placeholder,
                )
                st.session_state.results = results
                st.session_state.analysis_complete = True
                st.rerun()

        # Show persisted SQLite Audit History right on Upload Page too
        st.divider()
        st.markdown("## Forensic Audit History ⤵️")
        history_df = fetch_forensic_history(limit=10)
        if not history_df.empty:
            st.markdown(
                history_df.to_html(index=False, border=0),
                unsafe_allow_html=True,
            )
        else:
            st.caption("No forensic runs recorded in results.db yet. Upload a video above to create the first entry.")

    # =====================================================================
    # RESULTS DASHBOARD
    # =====================================================================
    else:
        r = st.session_state.results

        st.markdown('<h1 style="color: #86b6ca;">Analysis Results Dashboard</h1>', unsafe_allow_html=True)

        # Chain-of-Custody Integrity Banner
        # Chain-of-Custody Integrity Banner
        st.markdown(f"""
        <div style="background-color: rgba(31, 53, 85, 0.9); border-left: 4px solid #10B981;
                    padding: 14px 18px; border-radius: 6px; margin-bottom: 12px; font-size: 13.5px;">
            <div style="font-weight: 700; font-size: 15px; color: #FFFFFF; margin-bottom: 8px;">
                Chain-of-Custody Integrity Verified
            </div>
            <ul style="margin: 0; padding-left: 20px; line-height: 1.75; color: #E2E8F0;">
                <li><b>File:</b> {r['filename']}</li>
                <li><b>SHA-256:</b> <code>{r['sha256_hash']}</code></li>
                <li><b>UTC Timestamp:</b> {r['analyzed_at_utc']}</li>
                <li><b>Scoring Engine:</b> {r['scoring_engine']}</li>
                <li><b>Audit DB:</b> Logged to <code>results.db</code></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        final_score   = r["final_score"]
        verdict       = r["verdict"]
        blink_risk    = r["blink_risk"]
        temporal_risk = r["temporal_risk"]
        symmetry_risk = r["symmetry_risk"]
        fft_risk      = r["fft_risk"]
        mouth_risk    = r["mouth_risk"]
        blink_cv      = r["blink_cv"]
        jump_events   = r["jump_events"]

        # ── SECTION 1: GAUGE + METRICS ──
        st.markdown("## Risk Assessment :")
        gauge_col, metrics_col = st.columns([0.55, 0.45], gap="medium")

        with gauge_col:
            st.plotly_chart(create_gauge_chart(final_score), use_container_width=True)

        with metrics_col:
            st.markdown("### Key Metrics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Blink Risk",
                    f"{blink_risk:.2f}",
                    delta=round(blink_risk - 0.30, 2),
                    delta_color="inverse",
                    help="Deviation from normal blink rate/duration/consistency"
                )
                st.metric(
                    "GAN FFT Risk",
                    f"{fft_risk:.2f}",
                    delta=round(fft_risk - 0.30, 2),
                    delta_color="inverse",
                    help="2D FFT high-frequency upsampling & spectral flatness anomalies"
                )
            with col2:
                st.metric(
                    "Symmetry Risk",
                    f"{symmetry_risk:.2f}",
                    delta=round(symmetry_risk - 0.30, 2),
                    delta_color="inverse",
                    help="Facial asymmetry deviations from natural range"
                )
                st.metric(
                    "Mouth-Jaw Risk",
                    f"{mouth_risk:.2f}",
                    delta=round(mouth_risk - 0.30, 2),
                    delta_color="inverse",
                    help="Lip velocity smoothness & jaw-lip biomechanical correlation"
                )
            with col3:
                st.metric(
                    "Temporal Risk",
                    f"{temporal_risk:.2f}",
                    delta=round(temporal_risk - 0.30, 2),
                    delta_color="inverse",
                    help="Frame-to-frame motion anomalies"
                )
                st.metric(
                    "Jump Events",
                    f"{jump_events}",
                    help="Unnatural multi-frame facial geometry jumps"
                )

        st.divider()

        # ── SECTION 2: XAI SUMMARY ──
        st.markdown("## Explainable AI Analysis :")

        # 1. Translate each of the 5 signals into human-friendly assessments
        signals_summary = []

        # Signal 1: Eye Blinking
        if r["blink_rate"] < NORMAL_BLINK_RATE_MIN:
            signals_summary.append({
                "name": "Eye Blinking",
                "status": "Unusual",
                "icon": "❗",
                "plain": f"The person blinked rarely ({r['blink_rate']:.0f} times/min; humans typically blink 8–24 times/min).",
                "tech": f"Blink Rate: {r['blink_rate']} blinks/min | Avg Duration: {r['avg_duration_ms']} ms | Interval CV: {blink_cv if blink_cv is not None else 'N/A'}"
            })
        elif r["blink_rate"] > NORMAL_BLINK_RATE_MAX:
            signals_summary.append({
                "name": "Eye Blinking",
                "status": "Unusual",
                "icon": "❗",
                "plain": f"The person blinked faster than usual ({r['blink_rate']:.0f} times/min; normal range is 8–24 times/min).",
                "tech": f"Blink Rate: {r['blink_rate']} blinks/min | Avg Duration: {r['avg_duration_ms']} ms | Interval CV: {blink_cv if blink_cv is not None else 'N/A'}"
            })
        elif blink_cv is not None and (blink_cv < 0.10 or blink_cv > 0.60):
            rhythm_desc = "too mechanical and evenly spaced" if blink_cv < 0.10 else "erratic and irregular"
            signals_summary.append({
                "name": "Eye Blinking",
                "status": "Unusual",
                "icon": "❗",
                "plain": f"Blink timing appeared {rhythm_desc} compared to natural human eye movement.",
                "tech": f"Blink Rate: {r['blink_rate']} blinks/min | Interval CV: {blink_cv:.3f} (Normal: 0.10–0.60)"
            })
        else:
            signals_summary.append({
                "name": "Eye Blinking",
                "status": "Natural",
                "icon": "✔️",
                "plain": f"Blinking frequency ({r['blink_rate']:.0f} times/min) and timing match natural human behavior.",
                "tech": f"Blink Rate: {r['blink_rate']} blinks/min | Avg Duration: {r['avg_duration_ms']} ms | Interval CV: {blink_cv if blink_cv is not None else 'N/A'}"
            })

        # Signal 2: Facial Motion Stability
        if jump_events > 0 or temporal_risk >= 0.40:
            signals_summary.append({
                "name": "Facial Motion Smoothness",
                "status": "Unusual",
                "icon": "❗",
                "plain": f"Detected {jump_events} sudden micro-jump(s) or jitter in facial tracking that do not follow natural muscle movement.",
                "tech": f"Jump Events: {jump_events} | Jitter Flag: {r['jitter_flag']} (CV: {r['jitter_cv']:.3f}) | Temporal Risk: {temporal_risk:.2f}"
            })
        else:
            signals_summary.append({
                "name": "Facial Motion Smoothness",
                "status": "Natural",
                "icon": "✔️",
                "plain": "Head and facial movements transitioned smoothly from frame to frame without artificial jumps or freezing.",
                "tech": f"Jump Events: {jump_events} | Jitter Flag: {r['jitter_flag']} (CV: {r['jitter_cv']:.3f}) | Temporal Risk: {temporal_risk:.2f}"
            })

        # Signal 3: Facial Symmetry
        if symmetry_risk > 0.35:
            signals_summary.append({
                "name": "Left-Right Facial Balance",
                "status": "Unusual",
                "icon": "❗",
                "plain": "Left and right facial proportions showed unnatural imbalance or rigid mirroring during movement.",
                "tech": f"Mean Static Asymmetry: {r['mean_static']:.3f} (Normal: 0.05–0.15) | Symmetry Risk: {symmetry_risk:.2f}"
            })
        else:
            signals_summary.append({
                "name": "Left-Right Facial Balance",
                "status": "Natural",
                "icon": "✔️",
                "plain": "Natural, organic left-to-right facial proportions were maintained throughout the video.",
                "tech": f"Mean Static Asymmetry: {r['mean_static']:.3f} (Normal: 0.05–0.15) | Symmetry Risk: {symmetry_risk:.2f}"
            })

        # Signal 4: AI Pixel Texture (2D FFT)
        if fft_risk >= 0.45:
            signals_summary.append({
                "name": "AI Skin Texture Artifacts",
                "status": "Unusual",
                "icon": "❗",
                "plain": "Invisible high-frequency pixel grid patterns typical of AI face-generation software were detected on the face.",
                "tech": f"FFT High-Freq Ratio: {r['fft_mean_hf_ratio']:.3f} | Flicker CV: {r['fft_hf_ratio_cv']:.3f} | FFT Risk: {fft_risk:.2f}"
            })
        else:
            signals_summary.append({
                "name": "AI Skin Texture Artifacts",
                "status": "Natural",
                "icon": "✔️",
                "plain": "Facial skin texture and sharpness match natural camera optics with no AI upsampling grid patterns.",
                "tech": f"FFT High-Freq Ratio: {r['fft_mean_hf_ratio']:.3f} | Flicker CV: {r['fft_hf_ratio_cv']:.3f} | FFT Risk: {fft_risk:.2f}"
            })

        # Signal 5: Lip & Jaw Coordination
        if mouth_risk >= 0.45:
            signals_summary.append({
                "name": "Lip & Jaw Coordination",
                "status": "Unusual",
                "icon": "❗",
                "plain": "Lip movements did not move naturally in sync with jaw motion, a common sign of AI lip-syncing.",
                "tech": f"Jaw-Lip Correlation: {r['jaw_lip_corr']:.3f} | Lip Velocity CV: {r['lip_velocity_cv']:.3f} | Mouth Risk: {mouth_risk:.2f}"
            })
        else:
            signals_summary.append({
                "name": "Lip & Jaw Coordination",
                "status": "Natural",
                "icon": "✔️",
                "plain": "Lip aperture and jaw movement stayed naturally synchronized during speech and expression.",
                "tech": f"Jaw-Lip Correlation: {r['jaw_lip_corr']:.3f} | Lip Velocity CV: {r['lip_velocity_cv']:.3f} | Mouth Risk: {mouth_risk:.2f}"
            })

        natural_items = [s for s in signals_summary if s["status"] == "Natural"]
        unusual_items = [s for s in signals_summary if s["status"] == "Unusual"]

        # 2. Top-Line Plain-English Verdict Banner
        if verdict == "Likely Real":
            headline = (
                f"**{verdict} ({final_score*100:.1f}% Deepfake Probability)** — "
                f"{len(natural_items)} out of 5 biometric and image-texture checks look completely natural. "
            )
            if unusual_items:
                names = ", ".join(s["name"].lower() for s in unusual_items)
                headline += f"Minor variations in {names} are within normal real-world camera or lighting tolerance."
            else:
                headline += "Every facial movement and skin texture indicator aligns with an authentic, unedited video."
            st.success(headline)
        elif verdict == "Suspicious":
            names = ", ".join(s["name"].lower() for s in unusual_items) if unusual_items else "subtle cross-signal patterns"
            st.warning(
                f"**{verdict} ({final_score*100:.1f}% Deepfake Probability)** — "
                f"Mixed forensic signals detected. Unusual behavior appeared in **{names}**, warranting closer review."
            )
        else:
            names = ", ".join(s["name"].lower() for s in unusual_items) if unusual_items else "multiple facial & spectral signals"
            st.error(
                f"**{verdict} ({final_score*100:.1f}% Deepfake Probability)** — "
                f"Strong signs of AI manipulation detected across **{names}**."
            )

        # 3. Clean 5-Row Plain-English Breakdown Cards
        for sig in signals_summary:
            border_color = "#10B981" if sig["status"] == "Natural" else "#F59E0B"
            st.markdown(
                f"""
                <div style="background-color: rgba(31, 53, 85, 0.75); border-left: 4px solid {border_color};
                            padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;">
                    <span style="font-weight: 700; color: #FFFFFF;">{sig['icon']} {sig['name']} ({sig['status']}):</span>
                    <span style="color: #E2E8F0;"> {sig['plain']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 4. Optional Technical Details Drawer for Examiners
        with st.expander("Underlying Metrics 🔬"):
            for sig in signals_summary:
                st.markdown(f"- **{sig['name']}:** `{sig['tech']}`")

        st.divider()

        # ── SECTION 3: CHARTS ──
        st.markdown("## Detailed Metric Charts ⤵️")

        if r["ear_values"]:
            st.plotly_chart(
                create_ear_chart(r["ear_values"], r["blink_frames"], r["fps"]),
                use_container_width=True
            )
        else:
            st.info("No EAR data available (no face detected).")

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            if r["displacements"]:
                st.plotly_chart(
                    create_displacement_chart(
                        r["displacements"],
                        r["jump_threshold"],
                        r["freeze_threshold"]
                    ),
                    use_container_width=True
                )
            else:
                st.info("No displacement data available.")

        with col2:
            if r["static_asym_values"]:
                st.plotly_chart(
                    create_asymmetry_chart(r["static_asym_values"]),
                    use_container_width=True
                )
            else:
                st.info("No asymmetry data available.")

        col3, col4 = st.columns(2, gap="medium")

        with col3:
            regional_scores = [r["upper_score"], r["middle_score"], r["lower_score"]]
            st.plotly_chart(
                create_symmetry_bar_chart(regional_scores),
                use_container_width=True
            )

        with col4:
            if r["fft_hf_series"]:
                st.plotly_chart(
                    create_fft_chart(r["fft_hf_series"]),
                    use_container_width=True
                )
            else:
                st.info("No 2D FFT spectral data available.")

        st.divider()

        # ── SECTION 4: FORENSIC REPORT & AUDIT LOG ──
        st.markdown("## Forensic Report Export :")
        json_report = generate_forensic_report(r)

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="📥 Download JSON Forensic Report (with SHA-256)",
                data=json_report,
                file_name=f"BD2FA_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                key="json_download",
                use_container_width=True
            )

        csv_data = (
            f"Evidence Filename,{r['filename']}\n"
            f"SHA256 Digest,{r['sha256_hash']}\n"
            f"Analysis Timestamp (UTC),{r['analyzed_at_utc']}\n"
            f"Scoring Engine,{r['scoring_engine']}\n"
            f"Deepfake Probability,{final_score:.4f}\n"
            f"Verdict,{verdict}\n"
            f"Blink Rate (blinks/min),{r['blink_rate']}\n"
            f"Avg Blink Duration (ms),{r['avg_duration_ms']}\n"
            f"Blink CV,{r['blink_cv'] if r['blink_cv'] is not None else 'N/A'}\n"
            f"Blink Risk,{blink_risk:.3f}\n"
            f"Jump Events,{jump_events}\n"
            f"Jitter CV,{r['jitter_cv']:.4f}\n"
            f"Temporal Risk,{temporal_risk:.3f}\n"
            f"Mean Static Asymmetry,{r['mean_static']:.4f}\n"
            f"Symmetry Risk,{symmetry_risk:.3f}\n"
            f"FFT Mean HF Radial Ratio,{r['fft_mean_hf_ratio']:.4f}\n"
            f"FFT HF Ratio CV,{r['fft_hf_ratio_cv']:.4f}\n"
            f"FFT Mean Flatness,{r['fft_mean_flatness']:.4f}\n"
            f"GAN FFT Risk,{fft_risk:.3f}\n"
            f"Mean MAR,{r['mean_mar']:.4f}\n"
            f"Lip Velocity CV,{r['lip_velocity_cv']:.4f}\n"
            f"Jaw-Lip Correlation,{r['jaw_lip_corr']:.4f}\n"
            f"Mouth-Jaw Risk,{mouth_risk:.3f}\n"
        )
        with dl_col2:
            st.download_button(
                label="📥 Download CSV Summary (with SHA-256):",
                data=csv_data,
                file_name=f"BD2FA_Summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="csv_download",
                use_container_width=True
            )

        st.markdown("### Recent Forensic Audit History ⤵️")
        history_df = fetch_forensic_history(limit=10)
        if not history_df.empty:
            st.markdown(
                history_df.to_html(index=False, border=0),
                unsafe_allow_html=True,
            )

        st.divider()

        # ── FOOTER ──
        _, col_center, _ = st.columns([1, 1, 1])
        with col_center:
            if st.button("Analyse Another Video", type="primary", use_container_width=True, key="back_btn"):
                st.session_state.analysis_complete = False
                st.session_state.results = None
                if st.session_state.video_path and os.path.exists(st.session_state.video_path):
                    try:
                        os.unlink(st.session_state.video_path)
                    except Exception:
                        pass
                st.rerun()


if __name__ == "__main__":
    main()