import numpy as np
from PIL import Image, ImageFilter


def bicubic_upscale(image: np.ndarray, scale: int = 4) -> np.ndarray:
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    pil = Image.fromarray(image.astype(np.uint8))
    size = (pil.width * scale, pil.height * scale)
    return np.asarray(pil.resize(size, Image.Resampling.BICUBIC), dtype=np.uint8)


def acquire_lowres_raster(
    image: np.ndarray,
    *,
    scale: int = 4,
    dwell_fraction: float = 0.25,
    read_noise_sigma: float = 2.0,
    seed: int | None = None,
) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got {image.shape}")
    if dwell_fraction <= 0:
        raise ValueError(f"dwell_fraction must be positive, got {dwell_fraction}")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")

    rng = np.random.default_rng(seed)
    pil = Image.fromarray(image.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.5))
    low_size = (max(1, pil.width // scale), max(1, pil.height // scale))
    low = np.asarray(pil.resize(low_size, Image.Resampling.BICUBIC), dtype=np.float32)
    photons = np.maximum(low, 0.0) * dwell_fraction
    noisy = rng.poisson(photons).astype(np.float32) / dwell_fraction
    noisy += rng.normal(0.0, read_noise_sigma, size=noisy.shape).astype(np.float32)
    return noisy.clip(0, 255).round().astype(np.uint8)


def degrade_and_upscale(
    image: np.ndarray,
    *,
    scale: int = 4,
    dwell_fraction: float = 0.25,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    low = acquire_lowres_raster(image, scale=scale, dwell_fraction=dwell_fraction, seed=seed)
    return low, bicubic_upscale(low, scale=scale)
