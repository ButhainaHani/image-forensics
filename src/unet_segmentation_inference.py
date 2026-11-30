from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

IMG_SIZE = 256
DEFAULT_THRESHOLD = 0.3
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "outputs" / "ml_model" / "best_forensics_unet.pth"


def _compute_ela_from_bgr(bgr_img: np.ndarray, size: tuple[int, int], quality: int = 90) -> np.ndarray:
    resized = cv2.resize(bgr_img, size, interpolation=cv2.INTER_LINEAR)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode(".jpg", resized, encode_param)
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    diff = np.abs(resized.astype(np.float32) - dec.astype(np.float32))
    ela_gray = np.mean(diff, axis=2)

    p1, p99 = np.percentile(ela_gray, 1), np.percentile(ela_gray, 99)
    if p99 <= p1 + 1e-6:
        return np.zeros(size[::-1], dtype=np.float32)
    return np.clip((ela_gray - p1) / (p99 - p1), 0.0, 1.0).astype(np.float32)


def _compute_noise_freq_from_bgr(bgr_img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    resized = cv2.resize(bgr_img, size, interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    median_bg = cv2.medianBlur((gray * 255.0).astype(np.uint8), 5).astype(np.float32) / 255.0
    noise_map = np.abs(gray - median_bg)
    n_p1, n_p99 = np.percentile(noise_map, 1), np.percentile(noise_map, 99)
    if n_p99 > n_p1 + 1e-6:
        noise_map = np.clip((noise_map - n_p1) / (n_p99 - n_p1), 0.0, 1.0)
    else:
        noise_map = np.zeros_like(noise_map)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap = cv2.GaussianBlur(lap, (9, 9), 0)
    f_p1, f_p99 = np.percentile(lap, 1), np.percentile(lap, 99)
    if f_p99 > f_p1 + 1e-6:
        freq_map = np.clip((lap - f_p1) / (f_p99 - f_p1), 0.0, 1.0)
    else:
        freq_map = np.zeros_like(lap)

    return noise_map.astype(np.float32), freq_map.astype(np.float32)


@lru_cache(maxsize=1)
def load_unet_model(weights_path: str = str(DEFAULT_WEIGHTS_PATH), device_str: str | None = None):
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"U-Net weights not found at: {path}")

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=6,
        classes=1,
    ).to(device)

    state_dict = torch.load(str(path), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def predict_tamper_mask(
    image_bgr: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    weights_path: str = str(DEFAULT_WEIGHTS_PATH),
) -> dict:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Invalid input BGR image for U-Net segmentation.")

    orig_h, orig_w = image_bgr.shape[:2]
    model, device = load_unet_model(weights_path=weights_path)

    ela_full = _compute_ela_from_bgr(image_bgr, (orig_w, orig_h), quality=90)
    noise_full, freq_full = _compute_noise_freq_from_bgr(image_bgr, (orig_w, orig_h))

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb_r = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    ela_r = cv2.resize(ela_full, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    noise_r = cv2.resize(noise_full, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    freq_r = cv2.resize(freq_full, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    rgb_t = torch.from_numpy(rgb_r.transpose(2, 0, 1)).float() / 255.0
    extra_t = torch.from_numpy(np.stack([ela_r, noise_r, freq_r], axis=0)).float()
    inp = torch.cat([rgb_t, extra_t], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        prob_small = torch.sigmoid(model(inp))[0, 0].cpu().numpy()

    prob_map = cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    binary_mask = ((prob_map > threshold).astype(np.uint8)) * 255
    prob_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    prob_heatmap_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)

    return {
        "prob_map": prob_map,
        "prob_heatmap_bgr": prob_heatmap_bgr,
        "binary_mask": binary_mask,
        "threshold": float(threshold),
        "max_probability": float(np.max(prob_map)),
        "mean_probability": float(np.mean(prob_map)),
        "tampered_area_ratio": float(np.mean(binary_mask > 0)),
    }