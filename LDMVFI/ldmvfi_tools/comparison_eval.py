import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config

try:
    import lpips as ext_lpips
except Exception:  # pragma: no cover - optional dependency
    ext_lpips = None


@dataclass
class ComparisonResult:
    sequence: str
    psnr_linear: float
    psnr_ldmvfi: float
    ssim_linear: float
    ssim_ldmvfi: float
    lpips_linear: Optional[float]
    lpips_ldmvfi: Optional[float]
    runtime_ms: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_image(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image at {path}, got shape={arr.shape}.")
    return arr


def _to_tensor_minus1_1(img_hwc_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(img_hwc_uint8.astype(np.float32) / 127.5 - 1.0)
    return t.permute(2, 0, 1).unsqueeze(0).to(device)


def _to_uint8_hwc(img_chw_m11: torch.Tensor) -> np.ndarray:
    out = ((img_chw_m11.detach().cpu().numpy() + 1.0) * 127.5).clip(0, 255).round().astype(np.uint8)
    return np.transpose(out, (1, 2, 0))


def load_sequence_ids(dataset_root: Path, split: str = "sep_testlist.txt") -> List[str]:
    split_path = dataset_root / split
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")
    with split_path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_triplet(dataset_root: Path, seq: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    seq_dir = dataset_root / "sequences" / seq
    im3 = _read_image(seq_dir / "im3.png")
    im4 = _read_image(seq_dir / "im4.png")
    im5 = _read_image(seq_dir / "im5.png")
    return im3, im4, im5


def linear_interp(im3: np.ndarray, im5: np.ndarray) -> np.ndarray:
    return ((im3.astype(np.float32) + im5.astype(np.float32)) / 2.0).round().clip(0, 255).astype(np.uint8)


def load_model(config_path: Path, ckpt_path: Path, device: torch.device):
    cfg = OmegaConf.load(config_path)
    model = instantiate_from_config(cfg.model)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if len(missing) > 0:
        print(f"[WARN] Missing keys while loading checkpoint: {len(missing)}")
    if len(unexpected) > 0:
        print(f"[WARN] Unexpected keys while loading checkpoint: {len(unexpected)}")
    model = model.to(device).eval()
    return model


@torch.no_grad()
def ldmvfi_interp(
    model,
    im3: np.ndarray,
    im5: np.ndarray,
    use_ddim: bool = True,
    ddim_steps: int = 50,
    ddim_eta: float = 0.0,
) -> np.ndarray:
    device = next(model.parameters()).device
    f0 = _to_tensor_minus1_1(im3, device)
    f1 = _to_tensor_minus1_1(im5, device)
    xc = {"prev_frame": f0, "next_frame": f1}
    cond, phi_prev, phi_next = model.get_learned_conditioning(xc)
    if getattr(model, "use_phi_cross_attn", False):
        cond = {
            "latent_cond": cond,
            "phi_context": model._build_phi_crossattn_tokens(phi_prev, phi_next),
        }

    latent_h = cond["latent_cond"].shape[-2] if isinstance(cond, dict) else cond.shape[-2]
    latent_w = cond["latent_cond"].shape[-1] if isinstance(cond, dict) else cond.shape[-1]
    shape = (model.channels, latent_h, latent_w)

    if use_ddim:
        sampler = DDIMSampler(model)
        z, _ = sampler.sample(
            S=ddim_steps,
            batch_size=1,
            shape=shape,
            conditioning=cond,
            eta=ddim_eta,
            verbose=False,
        )
    else:
        z = model.sample_ddpm(conditioning=cond, batch_size=1, shape=shape, verbose=False)

    pred = model.decode_first_stage(z, xc, phi_prev, phi_next)[0]
    return _to_uint8_hwc(pred)


def _psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = np.mean((pred.astype(np.float32) - gt.astype(np.float32)) ** 2)
    if mse <= 1e-8:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def _ci95(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return 1.96 * arr.std(ddof=1) / math.sqrt(arr.size)


def _paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _prepare_lpips(device: torch.device):
    if ext_lpips is None:
        return None
    return ext_lpips.LPIPS(net="alex").to(device).eval()


def _lpips_score(lpips_fn, pred: np.ndarray, gt: np.ndarray, device: torch.device) -> Optional[float]:
    if lpips_fn is None:
        return None
    t1 = torch.from_numpy(pred.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    t2 = torch.from_numpy(gt.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        return float(lpips_fn(t1, t2, normalize=True).item())


def run_comparison(
    dataset_root: Path,
    config_path: Path,
    ckpt_path: Path,
    out_json: Optional[Path] = None,
    seed: int = 23,
    max_samples: Optional[int] = None,
    use_ddim: bool = True,
    ddim_steps: int = 50,
    ddim_eta: float = 0.0,
    compute_lpips: bool = True,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(config_path, ckpt_path, device=device)
    lpips_fn = _prepare_lpips(device) if compute_lpips else None

    seq_ids = load_sequence_ids(dataset_root)
    if max_samples is not None:
        seq_ids = seq_ids[: max(0, int(max_samples))]

    rows: List[ComparisonResult] = []
    for seq in seq_ids:
        im3, gt, im5 = load_triplet(dataset_root, seq)
        linear = linear_interp(im3, im5)

        start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        if start is not None and end is not None:
            start.record()
        pred = ldmvfi_interp(
            model=model,
            im3=im3,
            im5=im5,
            use_ddim=use_ddim,
            ddim_steps=ddim_steps,
            ddim_eta=ddim_eta,
        )
        if start is not None and end is not None:
            end.record()
            torch.cuda.synchronize()
            runtime_ms = float(start.elapsed_time(end))
        else:
            runtime_ms = 0.0

        if pred.shape != gt.shape:
            raise ValueError(f"Prediction/GT shape mismatch for {seq}: pred={pred.shape}, gt={gt.shape}")

        rows.append(
            ComparisonResult(
                sequence=seq,
                psnr_linear=_psnr(linear, gt),
                psnr_ldmvfi=_psnr(pred, gt),
                ssim_linear=float(ssim(linear, gt, data_range=255, channel_axis=2)),
                ssim_ldmvfi=float(ssim(pred, gt, data_range=255, channel_axis=2)),
                lpips_linear=_lpips_score(lpips_fn, linear, gt, device=device),
                lpips_ldmvfi=_lpips_score(lpips_fn, pred, gt, device=device),
                runtime_ms=runtime_ms,
            )
        )

    psnr_lin = np.array([r.psnr_linear for r in rows], dtype=np.float64)
    psnr_mod = np.array([r.psnr_ldmvfi for r in rows], dtype=np.float64)
    ssim_lin = np.array([r.ssim_linear for r in rows], dtype=np.float64)
    ssim_mod = np.array([r.ssim_ldmvfi for r in rows], dtype=np.float64)
    lp_lin = np.array([r.lpips_linear for r in rows if r.lpips_linear is not None], dtype=np.float64)
    lp_mod = np.array([r.lpips_ldmvfi for r in rows if r.lpips_ldmvfi is not None], dtype=np.float64)

    summary: Dict[str, object] = {
        "n": len(rows),
        "psnr": {
            "linear_mean": float(psnr_lin.mean()),
            "ldmvfi_mean": float(psnr_mod.mean()),
            "linear_ci95": _ci95(psnr_lin),
            "ldmvfi_ci95": _ci95(psnr_mod),
            "delta_mean": float((psnr_mod - psnr_lin).mean()),
            "delta_ci95": _paired_bootstrap_ci(psnr_mod - psnr_lin, seed=seed),
        },
        "ssim": {
            "linear_mean": float(ssim_lin.mean()),
            "ldmvfi_mean": float(ssim_mod.mean()),
            "linear_ci95": _ci95(ssim_lin),
            "ldmvfi_ci95": _ci95(ssim_mod),
            "delta_mean": float((ssim_mod - ssim_lin).mean()),
            "delta_ci95": _paired_bootstrap_ci(ssim_mod - ssim_lin, seed=seed),
        },
        "runtime_ms_mean": float(np.mean([r.runtime_ms for r in rows])),
        "ddim_steps": int(ddim_steps),
        "ddim_eta": float(ddim_eta),
    }
    if lp_lin.size > 0 and lp_mod.size > 0:
        summary["lpips"] = {
            "linear_mean": float(lp_lin.mean()),
            "ldmvfi_mean": float(lp_mod.mean()),
            "linear_ci95": _ci95(lp_lin),
            "ldmvfi_ci95": _ci95(lp_mod),
            "delta_mean": float((lp_mod - lp_lin).mean()),
            "delta_ci95": _paired_bootstrap_ci(lp_mod - lp_lin, seed=seed),
        }

    payload = {
        "summary": summary,
        "rows": [r.__dict__ for r in rows],
        "dataset_root": str(dataset_root),
        "config_path": str(config_path),
        "ckpt_path": str(ckpt_path),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

