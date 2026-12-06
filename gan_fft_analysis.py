import cv2
import numpy as np

# Constants matching BD2FA module conventions
FFT_ROI_SIZE = 128
FFT_MID_BAND_LOW = 0.20
FFT_HIGH_BAND_SPLIT = 0.50
FFT_HF_SIGMOID_CENTER = 0.68
FFT_HF_SIGMOID_SLOPE = 12.0


def extract_face_roi_gray(
    frame_rgb: np.ndarray,
    coords: np.ndarray,
    roi_size: int = FFT_ROI_SIZE,
    padding_ratio: float = 0.05,
) -> np.ndarray | None:
    """
    Crops the facial bounding box from a frame using (468, 2) pixel landmark coordinates
    and resizes it to a fixed square grayscale patch for consistent FFT frequency bins.
    """
    if frame_rgb is None or coords is None or len(coords) == 0:
        return None

    h, w = frame_rgb.shape[:2]
    xs = coords[:, 0]
    ys = coords[:, 1]

    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    min_y, max_y = float(np.min(ys)), float(np.max(ys))

    box_w = max_x - min_x
    box_h = max_y - min_y
    if box_w < 20 or box_h < 20:
        return None

    pad_x = box_w * padding_ratio
    pad_y = box_h * padding_ratio

    x1 = max(0, int(np.floor(min_x - pad_x)))
    y1 = max(0, int(np.floor(min_y - pad_y)))
    x2 = min(w, int(np.ceil(max_x + pad_x)))
    y2 = min(h, int(np.ceil(max_y + pad_y)))

    if x2 - x1 < 20 or y2 - y1 < 20:
        return None

    roi = frame_rgb[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (roi_size, roi_size), interpolation=cv2.INTER_AREA)


def analyze_frame_fft(
    frame_rgb: np.ndarray,
    coords: np.ndarray,
    roi_size: int = FFT_ROI_SIZE,
) -> dict | None:
    """
    Computes 2D FFT spectral metrics on a single frame's cropped face ROI:
      - hf_radial_ratio: Mean log-magnitude energy in outer high-frequency ring vs. mid-frequency band
      - spectral_flatness: Geometric-to-arithmetic mean ratio of high-frequency power (detects grid spikes)
      - frame_fft_risk: Smooth sigmoid-normalized [0, 1] artifact score
    """
    roi = extract_face_roi_gray(frame_rgb, coords, roi_size=roi_size)
    if roi is None:
        return None

    # Apply 2D Hann window to suppress boundary discontinuity leakage along crop edges
    hann_1d = np.hanning(roi_size).astype(np.float32)
    window = np.outer(hann_1d, hann_1d)
    windowed = roi.astype(np.float32) * window

    # 2D FFT shifted so DC (zero frequency) is at the center
    f_transform = np.fft.fft2(windowed)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.log1p(np.abs(f_shift))

    # Build radial distance grid from DC center
    cy, cx = roi_size // 2, roi_size // 2
    y_grid, x_grid = np.ogrid[:roi_size, :roi_size]
    radius = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)
    max_r = float(cy)

    mid_mask = (radius >= max_r * FFT_MID_BAND_LOW) & (radius < max_r * FFT_HIGH_BAND_SPLIT)
    high_mask = (radius >= max_r * FFT_HIGH_BAND_SPLIT) & (radius <= max_r)

    mid_energy = float(np.mean(magnitude[mid_mask])) + 1e-6
    high_vals = magnitude[high_mask]
    high_energy = float(np.mean(high_vals))

    hf_radial_ratio = high_energy / mid_energy

    # High-frequency spectral flatness (Wiener entropy): synthetic grid peaks lower flatness
    power_hf = np.square(np.abs(f_shift[high_mask])) + 1e-8
    geom_mean = float(np.exp(np.mean(np.log(power_hf))))
    arith_mean = float(np.mean(power_hf))
    spectral_flatness = geom_mean / arith_mean

    # Smooth continuous risk mapping (avoids hard step-function clustering)
    ratio_risk = 1.0 / (1.0 + np.exp(-FFT_HF_SIGMOID_SLOPE * (hf_radial_ratio - FFT_HF_SIGMOID_CENTER)))
    peak_risk = float(np.clip((0.35 - spectral_flatness) / 0.30, 0.0, 1.0))
    frame_fft_risk = float(np.clip(0.75 * ratio_risk + 0.25 * peak_risk, 0.0, 1.0))

    return {
        "hf_radial_ratio": hf_radial_ratio,
        "spectral_flatness": spectral_flatness,
        "frame_fft_risk": frame_fft_risk,
    }


def analyze_gan_fft(frame_fft_history: list[dict]) -> dict:
    """
    Aggregates per-frame FFT metrics across the video into ML-ready features and a risk score.
    """
    if not frame_fft_history:
        return {
            "fft_mean_hf_ratio": 0.0,
            "fft_std_hf_ratio": 0.0,
            "fft_hf_ratio_cv": 0.0,
            "fft_mean_flatness": 0.0,
            "fft_p90_risk": 0.0,
            "fft_risk": 0.0,
        }

    ratios = np.array([f["hf_radial_ratio"] for f in frame_fft_history], dtype=np.float64)
    flatness = np.array([f["spectral_flatness"] for f in frame_fft_history], dtype=np.float64)
    risks = np.array([f["frame_fft_risk"] for f in frame_fft_history], dtype=np.float64)

    mean_ratio = float(np.mean(ratios))
    std_ratio = float(np.std(ratios))
    # Temporal spectral inconsistency: frame-by-frame face-swap generators flicker in HF energy
    ratio_cv = float(std_ratio / (mean_ratio + 1e-6))
    mean_flatness = float(np.mean(flatness))
    p90_risk = float(np.percentile(risks, 90))

    # Blend sustained high-frequency energy with temporal spectral flicker
    flicker_risk = float(np.clip((ratio_cv - 0.04) / 0.12, 0.0, 1.0))
    fft_risk = float(np.clip(0.80 * float(np.mean(risks)) + 0.20 * flicker_risk, 0.0, 1.0))

    return {
        "fft_mean_hf_ratio": round(mean_ratio, 4),
        "fft_std_hf_ratio": round(std_ratio, 4),
        "fft_hf_ratio_cv": round(ratio_cv, 4),
        "fft_mean_flatness": round(mean_flatness, 4),
        "fft_p90_risk": round(p90_risk, 4),
        "fft_risk": round(fft_risk, 4),
    }