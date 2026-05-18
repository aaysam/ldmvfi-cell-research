from pathlib import Path

import numpy as np

from ldmvfi_cell.config import load_yaml
from ldmvfi_cell.data.vimeo import read_split, triplet_paths
from ldmvfi_cell.evaluation.artifacts import write_contact_sheet, write_csv
from ldmvfi_cell.evaluation.interpolation import linear_interpolate, read_rgb
from ldmvfi_cell.ldmvfi import LDMVFIConfig, LDMVFIInterpolator
from ldmvfi_cell.segmentation.cellpose_runner import CellposeSegmenter
from ldmvfi_cell.segmentation.metrics import foreground_metrics


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def run_all_test_sequence_segmentation(
    *,
    dataset_root: str | Path,
    out_dir: str | Path,
    ldmvfi_root: str | Path = "LDMVFI",
    ldmvfi_config: str | Path = "configs/ldmvfi/ldmvfi_microscopy_9frame.yaml",
    ldmvfi_checkpoint: str | Path = "checkpoints/ldmvfi/ldmvfi_microscopy_9frame.ckpt",
    split: str = "sep_testlist.txt",
    max_sequences: int | None = None,
    ddim_steps: int = 100,
    ddim_eta: float = 1.0,
    cellpose_model: str = "cyto3",
    use_gpu: bool = True,
) -> dict[str, object]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seq_ids = read_split(dataset_root, split)
    if max_sequences is not None:
        seq_ids = seq_ids[:max_sequences]

    ldmvfi = LDMVFIInterpolator(
        LDMVFIConfig(
            config_path=Path(ldmvfi_config),
            checkpoint_path=Path(ldmvfi_checkpoint),
            repo_path=Path(ldmvfi_root),
            ddim_steps=ddim_steps,
            ddim_eta=ddim_eta,
        )
    )
    segmenter = CellposeSegmenter(model_type=cellpose_model, use_gpu=use_gpu)
    metrics = {m: {k: [] for k in ("iou_fg", "dice_fg", "rel_cell_count_error", "rel_fg_area_error")} for m in ("Linear", "LDMVFI")}
    diameters = {m: [] for m in ("GT", "Linear", "LDMVFI")}
    counts = {m: [] for m in ("GT", "Linear", "LDMVFI")}
    rows: list[dict[str, object]] = []
    example = None

    for seq_id in seq_ids:
        paths = triplet_paths(dataset_root, seq_id)
        im3, im4, im5 = read_rgb(paths.im3), read_rgb(paths.im4), read_rgb(paths.im5)
        preds = {"Linear": linear_interpolate(im3, im5), "LDMVFI": ldmvfi.interpolate_midpoint(im3, im5)}
        mask_gt, diam_gt = segmenter.segment_with_diameter(im4, channels=[2, 3])
        counts["GT"].append(int(mask_gt.max()))
        diameters["GT"].append(diam_gt)

        masks = {"GT": mask_gt}
        for method, pred in preds.items():
            mask, diam = segmenter.segment_with_diameter(pred, channels=[2, 3])
            masks[method] = mask
            counts[method].append(int(mask.max()))
            diameters[method].append(diam)
            item = foreground_metrics(mask, mask_gt).to_dict()
            for key, value in item.items():
                metrics[method][key].append(value)
            rows.append({"sequence": seq_id, "method": method, **item})

        if example is None:
            example = (im4, preds["Linear"], preds["LDMVFI"], masks)
            np.save(out / "example_mask_gt_im4.npy", masks["GT"])
            np.save(out / "example_mask_linear_im4.npy", masks["Linear"])
            np.save(out / "example_mask_ldmvfi_im4.npy", masks["LDMVFI"])

    summary_rows = []
    for method in ("Linear", "LDMVFI"):
        iou_m, iou_s = _mean_std(metrics[method]["iou_fg"])
        dice_m, dice_s = _mean_std(metrics[method]["dice_fg"])
        count_m, count_s = _mean_std(metrics[method]["rel_cell_count_error"])
        area_m, area_s = _mean_std(metrics[method]["rel_fg_area_error"])
        summary_rows.append(
            {
                "method": method,
                "iou_fg_mean": iou_m,
                "iou_fg_std": iou_s,
                "dice_fg_mean": dice_m,
                "dice_fg_std": dice_s,
                "rel_cell_count_err_mean": count_m,
                "rel_cell_count_err_std": count_s,
                "rel_fg_area_err_mean": area_m,
                "rel_fg_area_err_std": area_s,
            }
        )

    diag_rows = []
    for group in ("GT", "Linear", "LDMVFI"):
        count_m, count_s = _mean_std(counts[group])
        diam_m, diam_s = _mean_std(diameters[group])
        diag_rows.append({"group": group, "cell_count_mean": count_m, "cell_count_std": count_s, "diameter_mean": diam_m, "diameter_std": diam_s})

    write_csv(out / "metrics_per_frame.csv", rows)
    write_csv(out / "all_sequences_metrics_summary.csv", summary_rows)
    write_csv(out / "all_sequences_count_and_diameter.csv", diag_rows)
    if example is not None:
        im4, linear, ldmvfi_pred, masks = example
        write_contact_sheet(
            out / "example_middle_frame_comparison.png",
            [[("GT im4", im4), ("Linear im4", linear), ("LDMVFI im4", ldmvfi_pred), ("GT mask", masks["GT"]), ("Linear mask", masks["Linear"]), ("LDMVFI mask", masks["LDMVFI"])]],
        )
    return {"n": len(seq_ids), "summary": summary_rows, "diagnostics": diag_rows, "out_dir": str(out)}


def run_segmentation_comparison_from_config(config_path: str | Path) -> dict[str, object]:
    cfg = load_yaml(config_path, forbid_absolute_paths=False)
    results_root = Path(cfg.get("results_root", "outputs/segmentation_comparison"))
    run_tag = str(cfg.get("run_tag", "run"))
    ldmvfi = cfg.get("ldmvfi", {})
    segmentation = cfg.get("segmentation", {})
    return run_all_test_sequence_segmentation(
        dataset_root=cfg["dataset_root"] if Path(cfg["dataset_root"]).exists() else "data/processed/cell_like_vimeo_multigap_10",
        out_dir=results_root / run_tag,
        ldmvfi_config=ldmvfi.get("config", "configs/ldmvfi/ldmvfi_microscopy_9frame.yaml"),
        ldmvfi_checkpoint=ldmvfi.get("checkpoint", "checkpoints/ldmvfi/ldmvfi_microscopy_9frame.ckpt"),
        ddim_steps=int(ldmvfi.get("ddim_steps", 100)),
        ddim_eta=float(ldmvfi.get("ddim_eta", 1.0)),
        cellpose_model=segmentation.get("model", "cyto3"),
        use_gpu=bool(segmentation.get("use_gpu", True)),
    )
