import math
from functools import lru_cache
from typing import Sequence

import numpy as np


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    mse = np.mean((pred.astype(np.float32) - target.astype(np.float32)) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((data_range**2) / mse))


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    try:
        from skimage.metrics import structural_similarity
    except Exception:
        mse = np.mean((pred.astype(np.float32) - target.astype(np.float32)) ** 2)
        return float(max(0.0, 1.0 - mse / (data_range**2)))
    return float(structural_similarity(pred, target, data_range=data_range, channel_axis=2))


@lru_cache(maxsize=2)
def _lpips_model(device: str):
    import lpips

    return lpips.LPIPS(net="alex").to(device).eval()


def lpips_distance(pred: np.ndarray, target: np.ndarray, *, device: str = "cuda") -> float | None:
    try:
        import torch
    except Exception:
        return None
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    try:
        model = _lpips_model(device)
    except Exception:
        return None

    def to_tensor(image: np.ndarray):
        arr = image.astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        return float(model(to_tensor(pred), to_tensor(target)).item())


def image_metrics(pred: np.ndarray, target: np.ndarray, *, include_lpips: bool = False) -> dict[str, float | None]:
    out: dict[str, float | None] = {"psnr": psnr(pred, target), "ssim": ssim(pred, target)}
    if include_lpips:
        out["lpips"] = lpips_distance(pred, target)
    return out


def ci95(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(1.96 * arr.std(ddof=1) / math.sqrt(arr.size))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 23,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot bootstrap an empty array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def summarize_paired(
    baseline: Sequence[float],
    method: Sequence[float],
    *,
    seed: int = 23,
) -> dict[str, float | tuple[float, float]]:
    base = np.asarray(baseline, dtype=np.float64)
    mod = np.asarray(method, dtype=np.float64)
    if base.shape != mod.shape:
        raise ValueError(f"Paired arrays differ: {base.shape} vs {mod.shape}")
    diff = mod - base
    return {
        "baseline_mean": float(base.mean()),
        "method_mean": float(mod.mean()),
        "baseline_ci95": ci95(base),
        "method_ci95": ci95(mod),
        "delta_mean": float(diff.mean()),
        "delta_ci95": bootstrap_ci(diff, seed=seed),
    }
