import json
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from tqdm import tqdm

from ldmvfi_cell.data.vimeo import read_split, triplet_paths
from ldmvfi_cell.evaluation.artifacts import write_contact_sheet, write_csv
from ldmvfi_cell.evaluation.metrics import image_metrics, summarize_paired
from ldmvfi_cell.ldmvfi import LDMVFIConfig, LDMVFIInterpolator


def read_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def linear_interpolate(prev: np.ndarray, nxt: np.ndarray, weight: float = 0.5) -> np.ndarray:
    out = (1.0 - weight) * prev.astype(np.float32) + weight * nxt.astype(np.float32)
    return out.round().clip(0, 255).astype(np.uint8)


def _make_predictor(
    method: str,
    ldmvfi_config: LDMVFIConfig | None,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    if method == "linear":
        return linear_interpolate
    if method == "ldmvfi":
        if ldmvfi_config is None:
            raise ValueError("ldmvfi_config is required for method='ldmvfi'")
        model = LDMVFIInterpolator(ldmvfi_config)
        return model.interpolate_midpoint
    raise ValueError(f"Unsupported interpolation method: {method}")


def run_interpolation_comparison(
    dataset_root: str | Path,
    *,
    method: str = "linear",
    split: str = "sep_testlist.txt",
    max_samples: int | None = None,
    out_json: str | Path | None = None,
    out_csv: str | Path | None = None,
    figures_dir: str | Path | None = None,
    max_figures: int = 4,
    include_lpips: bool = False,
    seed: int = 23,
    ldmvfi_config: LDMVFIConfig | None = None,
) -> dict[str, object]:
    ids = read_split(dataset_root, split)
    if max_samples is not None:
        ids = ids[:max_samples]
    if not ids:
        raise ValueError(f"No sequences found in {Path(dataset_root) / split}")

    predictor = _make_predictor(method, ldmvfi_config)
    rows: list[dict[str, object]] = []
    linear_psnr: list[float] = []
    method_psnr: list[float] = []
    linear_ssim: list[float] = []
    method_ssim: list[float] = []
    linear_lpips: list[float] = []
    method_lpips: list[float] = []
    figure_rows: list[list[tuple[str, np.ndarray]]] = []

    for sequence_id in tqdm(ids, desc=f"interpolation:{method}"):
        paths = triplet_paths(dataset_root, sequence_id)
        prev, target, nxt = read_rgb(paths.im3), read_rgb(paths.im4), read_rgb(paths.im5)
        linear = linear_interpolate(prev, nxt)
        pred = linear if method == "linear" else predictor(prev, nxt)
        base_metrics = image_metrics(linear, target, include_lpips=include_lpips)
        pred_metrics = image_metrics(pred, target, include_lpips=include_lpips)
        linear_psnr.append(base_metrics["psnr"])
        linear_ssim.append(base_metrics["ssim"])
        method_psnr.append(pred_metrics["psnr"])
        method_ssim.append(pred_metrics["ssim"])
        if include_lpips and base_metrics["lpips"] is not None and pred_metrics["lpips"] is not None:
            linear_lpips.append(float(base_metrics["lpips"]))
            method_lpips.append(float(pred_metrics["lpips"]))
        rows.append(
            {
                "sequence": sequence_id,
                "linear_psnr": base_metrics["psnr"],
                f"{method}_psnr": pred_metrics["psnr"],
                "linear_ssim": base_metrics["ssim"],
                f"{method}_ssim": pred_metrics["ssim"],
                "linear_lpips": base_metrics.get("lpips"),
                f"{method}_lpips": pred_metrics.get("lpips"),
            }
        )
        if figures_dir is not None and len(figure_rows) < max_figures:
            figure_rows.append([("prev", prev), ("linear", linear), (method, pred), ("target", target), ("next", nxt)])

    payload: dict[str, object] = {
        "method": method,
        "n": len(rows),
        "rows": rows,
        "summary": {
            "psnr": summarize_paired(linear_psnr, method_psnr, seed=seed),
            "ssim": summarize_paired(linear_ssim, method_ssim, seed=seed),
        },
    }
    if include_lpips and linear_lpips and len(linear_lpips) == len(rows):
        payload["summary"]["lpips"] = summarize_paired(linear_lpips, method_lpips, seed=seed)
    if out_json is not None:
        path = Path(out_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if out_csv is not None:
        write_csv(out_csv, rows)
    if figures_dir is not None:
        write_contact_sheet(Path(figures_dir) / f"{method}_comparison.png", figure_rows)
    return payload
