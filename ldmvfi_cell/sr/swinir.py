import hashlib
import random
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from ldmvfi_cell.data.vimeo import collect_frame_paths
from ldmvfi_cell.evaluation.artifacts import write_loss_history, write_metric_artifacts
from ldmvfi_cell.evaluation.metrics import image_metrics
from ldmvfi_cell.sr.care import charbonnier_loss, numpy_to_tensor, save_checkpoint, tensor_to_numpy
from ldmvfi_cell.sr.datasets import load_image
from ldmvfi_cell.sr.degradation import degrade_and_upscale

SWINIR_LIGHTWEIGHT_X4_URL = (
    "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
    "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth"
)


def build_swinir_x4():
    try:
        from basicsr.archs.swinir_arch import SwinIR
    except Exception as exc:
        raise RuntimeError("Install basicsr to fine-tune SwinIR.") from exc
    return SwinIR(
        upscale=4,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6],
        embed_dim=60,
        num_heads=[6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffledirect",
        resi_connection="1conv",
    )


def stable_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _crop_to_scale(img: np.ndarray, size: int, *, scale: int, random_crop: bool, seed: int) -> np.ndarray:
    h, w = img.shape[:2]
    size = min(size, h - h % scale, w - w % scale)
    if size <= 0:
        raise ValueError(f"Image too small for scale={scale}: {img.shape}")
    if random_crop:
        rng = random.Random(seed)
        y0 = rng.randint(0, h - size)
        x0 = rng.randint(0, w - size)
        y0 -= y0 % scale
        x0 -= x0 % scale
    else:
        y0 = (h - size) // 2
        x0 = (w - size) // 2
        y0 -= y0 % scale
        x0 -= x0 % scale
    return img[y0 : y0 + size, x0 : x0 + size]


class SwinIRTorchDataset:
    def __init__(
        self,
        frame_paths: list[str | Path],
        *,
        crop: int = 128,
        scale: int = 4,
        dwell_fraction: float = 1.6,
        seed: int = 42,
    ):
        self.frame_paths = [Path(path) for path in frame_paths]
        self.crop = crop
        self.scale = scale
        self.dwell_fraction = dwell_fraction
        self.seed = seed

    def __len__(self) -> int:
        return len(self.frame_paths)

    def __getitem__(self, index: int):
        path = self.frame_paths[index % len(self.frame_paths)]
        hr = _crop_to_scale(
            load_image(path),
            self.crop,
            scale=self.scale,
            random_crop=True,
            seed=stable_seed(path, index, self.seed),
        )
        lr, _ = degrade_and_upscale(
            hr,
            scale=self.scale,
            dwell_fraction=self.dwell_fraction,
            seed=stable_seed(path, "lr", index, self.seed),
        )
        return numpy_to_tensor(lr), numpy_to_tensor(hr)


def _validation_loss(
    model,
    frame_paths: list[Path],
    device,
    *,
    val_crop: int,
    scale: int,
    dwell_fraction: float,
    seed: int,
) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for path in frame_paths:
            gt = _crop_to_scale(
                load_image(path),
                val_crop,
                scale=scale,
                random_crop=False,
                seed=seed,
            )
            lr, _ = degrade_and_upscale(
                gt,
                scale=scale,
                dwell_fraction=dwell_fraction,
                seed=stable_seed(path, "val_loss", seed),
            )
            pred = model(numpy_to_tensor(lr).unsqueeze(0).to(device))
            target = numpy_to_tensor(gt).unsqueeze(0).to(device)
            losses.append(float(charbonnier_loss(pred, target).item()))
    model.train()
    return float(np.mean(losses)) if losses else 0.0


def _write_validation_artifacts(
    model,
    frame_paths: list[Path],
    device,
    run_dir: Path,
    *,
    val_crop: int,
    scale: int,
    dwell_fraction: float,
    seed: int,
) -> dict[str, str]:
    import torch

    model.eval()
    rows: list[dict[str, object]] = []
    figure_rows: list[list[tuple[str, np.ndarray]]] = []
    with torch.no_grad():
        for idx, path in enumerate(frame_paths):
            target = _crop_to_scale(load_image(path), val_crop, scale=scale, random_crop=False, seed=seed)
            low_res, bicubic = degrade_and_upscale(
                target,
                scale=scale,
                dwell_fraction=dwell_fraction,
                seed=stable_seed(path, "val_metrics", seed),
            )
            pred = model(numpy_to_tensor(low_res).unsqueeze(0).to(device))[0]
            pred_np = tensor_to_numpy(pred)
            bicubic_metrics = image_metrics(bicubic, target)
            pred_metrics = image_metrics(pred_np, target)
            rows.append(
                {
                    "frame": str(path),
                    "bicubic_psnr": bicubic_metrics["psnr"],
                    "pred_psnr": pred_metrics["psnr"],
                    "bicubic_ssim": bicubic_metrics["ssim"],
                    "pred_ssim": pred_metrics["ssim"],
                }
            )
            if len(figure_rows) < 4:
                figure_rows.append([("bicubic", bicubic), ("prediction", pred_np), ("target", target)])
    model.train()

    return write_metric_artifacts(run_dir, rows, figure_rows, ("bicubic_psnr", "pred_psnr", "bicubic_ssim", "pred_ssim"))


def _load_pretrained(model, weights_path: Path, weights_url: str) -> bool:
    import torch

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    if not weights_path.exists():
        try:
            print("Downloading SwinIR open weights...")
            urllib.request.urlretrieve(weights_url, weights_path)
        except Exception as err:
            print("[WARN] Could not download SwinIR weights; continuing from random init:", err)
    if not weights_path.exists():
        print("SwinIR weights unavailable in this run.")
        return False
    raw = torch.load(weights_path, map_location="cpu")
    state = raw.get("params_ema") or raw.get("params") or raw
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("Loaded SwinIR weights. Missing:", len(missing), "Unexpected:", len(unexpected))
    return True


def train_swinir_x4(
    *,
    dataset_root: str | Path,
    out: str | Path,
    weights_url: str = SWINIR_LIGHTWEIGHT_X4_URL,
    max_steps: int = 30,
    batch_size: int = 1,
    lr: float = 1e-5,
    scale: int = 4,
    dwell_fraction: float = 1.6,
    hr_crop: int = 128,
    val_crop: int = 256,
    val_max_sequences: int = 1,
    seed: int = 42,
) -> dict[str, object]:
    import torch
    from torch.utils.data import DataLoader

    dataset_root = Path(dataset_root)
    out = Path(out)
    run_dir = out.parent
    run_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_frames = collect_frame_paths(dataset_root, "sep_trainlist.txt")
    val_frames = collect_frame_paths(dataset_root, "sep_testlist.txt")[:val_max_sequences * 3]
    model = build_swinir_x4().to(device)
    weights_path = run_dir / "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth"
    loaded_pretrained = _load_pretrained(model, weights_path, weights_url)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loader = DataLoader(
        SwinIRTorchDataset(
            train_frames,
            crop=hr_crop,
            scale=scale,
            dwell_fraction=dwell_fraction,
            seed=seed,
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    step = 0
    model.train()
    while step < max_steps:
        for low_res, target in loader:
            low_res = low_res.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = charbonnier_loss(model(low_res), target)
            loss.backward()
            optimizer.step()

            step += 1
            train_losses.append(float(loss.item()))
            val_loss = _validation_loss(
                model,
                val_frames,
                device,
                val_crop=val_crop,
                scale=scale,
                dwell_fraction=dwell_fraction,
                seed=seed,
            )
            val_losses.append(val_loss)
            print(f"step {step}/{max_steps} train_loss={train_losses[-1]:.5f} val_loss={val_loss:.5f}")
            if step >= max_steps:
                break

    history_path = run_dir / "loss_history.csv"
    write_loss_history(history_path, train_losses, val_losses)
    save_checkpoint(
        out,
        model,
        config={
            "dataset_root": str(dataset_root),
            "loaded_pretrained": loaded_pretrained,
            "weights_url": weights_url,
            "scale": scale,
            "dwell_fraction": dwell_fraction,
            "max_steps": max_steps,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
        },
    )
    artifacts = _write_validation_artifacts(
        model,
        val_frames,
        device,
        run_dir,
        val_crop=val_crop,
        scale=scale,
        dwell_fraction=dwell_fraction,
        seed=seed,
    )
    return {
        "checkpoint": str(out),
        "loss_history": str(history_path),
        **artifacts,
        "device": str(device),
        "steps": step,
        "loaded_pretrained": loaded_pretrained,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_val_loss": val_losses[-1] if val_losses else None,
    }
