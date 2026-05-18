from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentationMetrics:
    iou_fg: float
    dice_fg: float
    rel_cell_count_error: float
    rel_fg_area_error: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _safe_div(num: float, den: float) -> float:
    return 0.0 if den == 0 else float(num / den)


def foreground_metrics(pred_mask: np.ndarray, target_mask: np.ndarray) -> SegmentationMetrics:
    pred_fg = np.asarray(pred_mask) > 0
    target_fg = np.asarray(target_mask) > 0
    intersection = np.logical_and(pred_fg, target_fg).sum()
    union = np.logical_or(pred_fg, target_fg).sum()
    pred_area = pred_fg.sum()
    target_area = target_fg.sum()

    pred_count = int(np.max(pred_mask)) if pred_mask.size else 0
    target_count = int(np.max(target_mask)) if target_mask.size else 0

    return SegmentationMetrics(
        iou_fg=_safe_div(intersection, union),
        dice_fg=_safe_div(2 * intersection, pred_area + target_area),
        rel_cell_count_error=_safe_div(abs(pred_count - target_count), max(target_count, 1)),
        rel_fg_area_error=_safe_div(abs(pred_area - target_area), max(target_area, 1)),
    )
