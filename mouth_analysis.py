import numpy as np

# MediaPipe 468 FaceMesh landmark indices
UPPER_INNER_LIP = 13
LOWER_INNER_LIP = 14
UPPER_OUTER_LIP = 0
LOWER_OUTER_LIP = 17
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
CHIN_TIP = 152
NOSE_BRIDGE = 6
LEFT_EYE_OUTER = 263
RIGHT_EYE_OUTER = 33

# Continuous normalization thresholds
MAR_ACTIVE_CV_THRESH = 0.12
LIP_JITTER_CV_LOW = 0.60
LIP_JITTER_CV_HIGH = 1.80
JAW_LIP_CORR_EXPECTED = 0.65


def calculate_mar(landmarks: np.ndarray) -> float:
    """
    Computes Vertical Mouth Aspect Ratio (MAR) from (468, 2) pixel coordinates.
    Averages inner and outer vertical lip aperture divided by horizontal mouth width.
    """
    mouth_width = float(np.linalg.norm(landmarks[MOUTH_RIGHT] - landmarks[MOUTH_LEFT]))
    if mouth_width < 1e-6:
        return 0.0

    inner_height = float(np.linalg.norm(landmarks[LOWER_INNER_LIP] - landmarks[UPPER_INNER_LIP]))
    outer_height = float(np.linalg.norm(landmarks[LOWER_OUTER_LIP] - landmarks[UPPER_OUTER_LIP]))
    avg_height = 0.5 * (inner_height + outer_height)
    return avg_height / mouth_width


def calculate_jaw_extension(landmarks: np.ndarray) -> float:
    """
    Computes scale-normalized vertical jaw drop (nose bridge to chin distance divided by
    inter-ocular outer width) so camera zoom/depth changes do not distort jaw tracking.
    """
    ocular_width = float(np.linalg.norm(landmarks[LEFT_EYE_OUTER] - landmarks[RIGHT_EYE_OUTER]))
    if ocular_width < 1e-6:
        return 0.0

    jaw_dist = float(np.linalg.norm(landmarks[CHIN_TIP] - landmarks[NOSE_BRIDGE]))
    return jaw_dist / ocular_width


def analyze_mouth(landmarks_history: list[np.ndarray], fps: float) -> dict:
    """
    Extracts Mouth-Jaw & Lip-Motion Consistency metrics from landmarks_history
    (list of (468, 2) pixel coordinate arrays matching temporal_analysis/symmetry_analysis):
      - mean_mar, std_mar, mar_cv: Mouth opening dynamics
      - lip_velocity_cv: Normalized frame-to-frame lip velocity irregularity
      - lip_accel_norm: Second-derivative lip smoothness (detects lip-sync micro-jitter)
      - jaw_lip_corr: Pearson correlation between MAR and jaw extension
      - mouth_risk: Continuous [0, 1] behavioral anomaly score
    """
    if len(landmarks_history) < 5:
        return {
            "mean_mar": 0.0,
            "std_mar": 0.0,
            "mar_cv": 0.0,
            "lip_velocity_cv": 0.0,
            "lip_accel_norm": 0.0,
            "jaw_lip_corr": 0.0,
            "mouth_risk": 0.0,
        }

    mar_series = np.empty(len(landmarks_history), dtype=np.float64)
    jaw_series = np.empty(len(landmarks_history), dtype=np.float64)
    rel_lip_centers = np.empty((len(landmarks_history), 2), dtype=np.float64)

    for i, coords in enumerate(landmarks_history):
        mar_series[i] = calculate_mar(coords)
        jaw_series[i] = calculate_jaw_extension(coords)

        # Anchor lip center relative to nose bridge & normalize by ocular width
        # so global head translation doesn't masquerade as lip movement
        ocular_w = float(np.linalg.norm(coords[LEFT_EYE_OUTER] - coords[RIGHT_EYE_OUTER])) + 1e-6
        lip_mid = 0.5 * (coords[UPPER_INNER_LIP] + coords[LOWER_INNER_LIP])
        rel_lip_centers[i] = (lip_mid - coords[NOSE_BRIDGE]) / ocular_w

    # 1. Vertical MAR statistics
    mean_mar = float(np.mean(mar_series))
    std_mar = float(np.std(mar_series))
    mar_cv = float(std_mar / (mean_mar + 1e-6))

    # 2. Lip velocity & acceleration smoothness (scale-invariant)
    dt = 1.0 / max(fps, 1.0)
    lip_vel = np.linalg.norm(np.diff(rel_lip_centers, axis=0), axis=1) / dt
    mean_vel = float(np.mean(lip_vel))
    lip_velocity_cv = float(np.std(lip_vel) / (mean_vel + 1e-6))

    if len(lip_vel) >= 2:
        lip_accel = np.abs(np.diff(lip_vel)) / dt
        lip_accel_norm = float(np.mean(lip_accel) / (mean_vel + 1e-6))
    else:
        lip_accel_norm = 0.0

    # 3. Biomechanical Jaw-Lip Correlation
    if std_mar > 1e-5 and float(np.std(jaw_series)) > 1e-5:
        corr_matrix = np.corrcoef(mar_series, jaw_series)
        jaw_lip_corr = float(np.nan_to_num(corr_matrix[0, 1], nan=0.0))
    else:
        jaw_lip_corr = 0.0

    # 4. Continuous risk computation (no hard step spikes)
    jitter_risk = float(
        np.clip((lip_velocity_cv - LIP_JITTER_CV_LOW) / (LIP_JITTER_CV_HIGH - LIP_JITTER_CV_LOW), 0.0, 1.0)
    )

    # Decoupled jaw-lip motion is suspicious primarily when the mouth is actively moving
    if mar_cv >= MAR_ACTIVE_CV_THRESH:
        desync_risk = float(np.clip((JAW_LIP_CORR_EXPECTED - jaw_lip_corr) / JAW_LIP_CORR_EXPECTED, 0.0, 1.0))
    else:
        # Static/closed mouth: low baseline uncertainty instead of false alarm
        desync_risk = 0.15

    mouth_risk = float(np.clip(0.55 * desync_risk + 0.45 * jitter_risk, 0.0, 1.0))

    return {
        "mean_mar": round(mean_mar, 4),
        "std_mar": round(std_mar, 4),
        "mar_cv": round(mar_cv, 4),
        "lip_velocity_cv": round(lip_velocity_cv, 4),
        "lip_accel_norm": round(lip_accel_norm, 4),
        "jaw_lip_corr": round(jaw_lip_corr, 4),
        "mouth_risk": round(mouth_risk, 4),
    }