from pathlib import Path

import numpy as np

from ldmvfi_cell.evaluation.artifacts import write_loss_history, write_metric_artifacts
from ldmvfi_cell.evaluation.metrics import image_metrics
from ldmvfi_cell.sr.datasets import SRFramePairs


def build_care_unet():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        raise RuntimeError("Install torch to train CARE.") from exc

    class CAREUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 3, 3, padding=1),
            )

        def forward(self, x):
            return torch.clamp(x + self.net(x), 0.0, 1.0)

    return CAREUNet()


def numpy_to_tensor(image: np.ndarray):
    import torch

    return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)


def tensor_to_numpy(tensor) -> np.ndarray:
    arr = tensor.detach().cpu().clamp(0, 1).numpy()
    return (np.transpose(arr, (1, 2, 0)) * 255.0).round().astype(np.uint8)


def charbonnier_loss(pred, target, eps: float = 1e-3):
    import torch

    return torch.sqrt((pred - target) ** 2 + eps**2).mean()


class CareTorchDataset:
    def __init__(self, pairs: SRFramePairs):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        degraded, target = self.pairs[index]
        return numpy_to_tensor(degraded), numpy_to_tensor(target)


def _validation_loss(model, val_dataset: CareTorchDataset, device, max_items: int | None = None) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    n_items = len(val_dataset) if max_items is None else min(len(val_dataset), max_items)
    with torch.no_grad():
        for idx in range(n_items):
            x, y = val_dataset[idx]
            x = x.unsqueeze(0).to(device)
            y = y.unsqueeze(0).to(device)
            losses.append(float(charbonnier_loss(model(x), y).item()))
    model.train()
    return float(np.mean(losses)) if losses else 0.0


def _write_validation_artifacts(
    model,
    val_pairs: SRFramePairs,
    device,
    run_dir: Path,
    *,
    max_items: int | None,
) -> dict[str, str]:
    import torch

    model.eval()
    rows: list[dict[str, object]] = []
    figure_rows: list[list[tuple[str, np.ndarray]]] = []
    n_items = len(val_pairs) if max_items is None else min(len(val_pairs), max_items)
    with torch.no_grad():
        for idx in range(n_items):
            degraded, target = val_pairs[idx]
            pred = model(numpy_to_tensor(degraded).unsqueeze(0).to(device))[0]
            pred_np = tensor_to_numpy(pred)
            input_metrics = image_metrics(degraded, target)
            pred_metrics = image_metrics(pred_np, target)
            rows.append(
                {
                    "frame": idx,
                    "input_psnr": input_metrics["psnr"],
                    "pred_psnr": pred_metrics["psnr"],
                    "input_ssim": input_metrics["ssim"],
                    "pred_ssim": pred_metrics["ssim"],
                }
            )
            if len(figure_rows) < 4:
                figure_rows.append([("input", degraded), ("prediction", pred_np), ("target", target)])
    model.train()

    return write_metric_artifacts(run_dir, rows, figure_rows, ("input_psnr", "pred_psnr", "input_ssim", "pred_ssim"))


def train_care_x4(
    *,
    dataset_root: str | Path,
    out: str | Path,
    max_steps: int = 30,
    batch_size: int = 1,
    lr: float = 2e-4,
    scale: int = 4,
    dwell_fraction: float = 0.25,
    seed: int = 23,
    val_max_frames: int | None = 9,
) -> dict[str, object]:
    import torch
    from torch.utils.data import DataLoader

    dataset_root = Path(dataset_root)
    out = Path(out)
    run_dir = out.parent
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_pairs = SRFramePairs.from_vimeo_split(
        dataset_root,
        "sep_trainlist.txt",
        scale=scale,
        dwell_fraction=dwell_fraction,
        seed=seed,
    )
    val_pairs = SRFramePairs.from_vimeo_split(
        dataset_root,
        "sep_testlist.txt",
        scale=scale,
        dwell_fraction=dwell_fraction,
        seed=seed + 10_000,
    )
    train_dataset = CareTorchDataset(train_pairs)
    val_dataset = CareTorchDataset(val_pairs)

    model = build_care_unet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    train_losses: list[float] = []
    val_losses: list[float] = []
    step = 0
    model.train()

    while step < max_steps:
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = charbonnier_loss(model(x), y)
            loss.backward()
            optimizer.step()

            step += 1
            train_losses.append(float(loss.item()))
            val_loss = _validation_loss(model, val_dataset, device, val_max_frames)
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
            "scale": scale,
            "dwell_fraction": dwell_fraction,
            "max_steps": max_steps,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
        },
    )
    artifacts = _write_validation_artifacts(model, val_pairs, device, run_dir, max_items=val_max_frames)
    return {
        "checkpoint": str(out),
        "loss_history": str(history_path),
        **artifacts,
        "device": str(device),
        "steps": step,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_val_loss": val_losses[-1] if val_losses else None,
    }


def save_checkpoint(path: str | Path, model, *, config: dict[str, object]) -> None:
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config}, out)
