import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        return
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_metrics(rows: list[dict[str, object]], metrics: tuple[str, ...]) -> list[dict[str, object]]:
    summary: dict[str, object] = {"n": len(rows)}
    for metric in metrics:
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        summary[f"{metric}_mean"] = float(values.mean()) if values.size else 0.0
        summary[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return [summary]


def write_loss_history(path: str | Path, train_losses: list[float], val_losses: list[float]) -> None:
    write_csv(
        path,
        [
            {"step": step, "train_loss": train_loss, "val_loss": val_loss}
            for step, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses, strict=True), start=1)
        ],
    )


def write_metric_artifacts(
    run_dir: str | Path,
    rows: list[dict[str, object]],
    figures: list[list[tuple[str, np.ndarray]]],
    metrics: tuple[str, ...],
) -> dict[str, str]:
    run_dir = Path(run_dir)
    paths = {
        "metrics_per_frame": run_dir / "metrics_per_frame.csv",
        "metrics_summary": run_dir / "metrics_summary.csv",
        "figure": run_dir / "gt_vs_preds.png",
    }
    write_csv(paths["metrics_per_frame"], rows)
    write_csv(paths["metrics_summary"], summarize_metrics(rows, metrics))
    write_contact_sheet(paths["figure"], figures)
    return {key: str(path) for key, path in paths.items()}


def write_contact_sheet(
    path: str | Path,
    rows: list[list[tuple[str, np.ndarray]]],
    *,
    thumb_width: int = 192,
) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label_h = 20
    gap = 6
    prepared: list[list[tuple[str, Image.Image]]] = []
    cell_h = 0
    for row in rows:
        out_row = []
        for label, arr in row:
            img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
            scale = thumb_width / img.width
            img = img.resize((thumb_width, max(1, int(img.height * scale))), Image.Resampling.BICUBIC)
            cell_h = max(cell_h, img.height + label_h)
            out_row.append((label, img))
        prepared.append(out_row)

    cols = max(len(row) for row in prepared)
    canvas = Image.new("RGB", (cols * thumb_width + (cols + 1) * gap, len(prepared) * cell_h + (len(prepared) + 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    for y, row in enumerate(prepared):
        for x, (label, img) in enumerate(row):
            left = gap + x * (thumb_width + gap)
            top = gap + y * (cell_h + gap)
            draw.text((left, top), label, fill=(0, 0, 0))
            canvas.paste(img, (left, top + label_h))
    canvas.save(path)
