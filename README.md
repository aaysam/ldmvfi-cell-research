# LDMVFI Cell Research

Clean repo for microscopy frame interpolation, super-resolution baselines, and segmentation evaluation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Heavy methods need GPU-capable PyTorch and their external model downloads. Large files are not tracked.

## Data Layout

```text
data/raw/CellSpheroidData/*.tif
data/processed/
checkpoints/ldmvfi/
checkpoints/sr/
outputs/
```

## Data Preparation

```bash
prepare-multigap-data --config configs/data/cell_multigap.yaml
```

This creates `data/processed/cell_like_vimeo_multigap_{2,5,10,20}` with `im3.png`, `im4.png`, `im5.png` triplets and TIFF-level train/test splits.

## LDMVFI Training

Train the VQ first stage, then the diffusion model:

```bash
python LDMVFI/main.py --base configs/ldmvfi/autoencoder_microscopy_10gap.yaml -t --gpus 0,
python LDMVFI/main.py --base configs/ldmvfi/ldmvfi_microscopy_9frame.yaml -t --gpus 0,
```

Copy final checkpoints back to:

```text
checkpoints/ldmvfi/vqflow_microscopy_10gap.ckpt
checkpoints/ldmvfi/ldmvfi_microscopy_9frame.ckpt
```

## Frame Interpolation

```bash
run-frame-interpolation \
  --dataset-root data/processed/cell_like_vimeo_multigap_10 \
  --method ldmvfi \
  --ldmvfi-root LDMVFI \
  --ldmvfi-config configs/ldmvfi/ldmvfi_microscopy_9frame.yaml \
  --ldmvfi-checkpoint checkpoints/ldmvfi/ldmvfi_microscopy_9frame.ckpt \
  --out-json outputs/interpolation/ldmvfi_comparison.json \
  --out-csv outputs/interpolation/ldmvfi_metrics_per_frame.csv \
  --figures-dir outputs/interpolation/figures \
  --lpips
```

For the linear baseline, use `--method linear` and omit LDMVFI options.

## Super-Resolution

CARE training:

```bash
train-care-x4 \
  --dataset-root data/processed/cell_like_vimeo_multigap_10 \
  --out outputs/sr/care_unet_cell_sr_x4.pt \
  --max-steps 30 \
  --batch-size 1 \
  --lr 2e-4 \
  --val-max-frames 9
```

SwinIR fine-tuning:

```bash
finetune-swinir-x4 \
  --dataset-root data/processed/cell_like_vimeo_multigap_10 \
  --out outputs/sr/swinir_cell_x4_finetuned.pt \
  --max-steps 30 \
  --batch-size 1 \
  --lr 1e-5 \
  --dwell-fraction 1.6 \
  --hr-crop 128 \
  --val-crop 256 \
  --val-max-sequences 1
```

Copy final SR checkpoints to `checkpoints/sr/` if you want the segmentation comparison config to consume stable checkpoint paths.

## Segmentation Comparison

```bash
run-segmentation-comparison --config configs/experiments/segmentation_comparison.yaml
```

Full runs require LDMVFI, SR checkpoints, Cellpose, and external SR model dependencies. The config expects:

```text
checkpoints/sr/care_unet_cell_sr_x4.pt
checkpoints/sr/swinir_cell_x4_finetuned.pt
checkpoints/ldmvfi/ldmvfi_microscopy_9frame.ckpt
```

Outputs go to `outputs/segmentation_comparison/<run_tag>/`.

## Common Outputs

```text
outputs/interpolation/*.json
outputs/interpolation/figures/*_comparison.png
outputs/sr/*.pt
outputs/sr/loss_history.csv
outputs/sr/metrics_summary.csv
outputs/sr/gt_vs_preds.png
outputs/segmentation_comparison/<run_tag>/
```

## Results

The thesis result summary is in `docs/thesis_results.md`.
