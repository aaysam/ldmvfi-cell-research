import argparse
import json
from pathlib import Path

from ldmvfi_cell.sr.swinir import SWINIR_LIGHTWEIGHT_X4_URL, train_swinir_x4


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SwinIR x4 on cell microscopy frames.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/sr/swinir_cell_x4_finetuned.pt"))
    parser.add_argument("--weights-url", default=SWINIR_LIGHTWEIGHT_X4_URL)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--dwell-fraction", type=float, default=1.6)
    parser.add_argument("--hr-crop", type=int, default=128)
    parser.add_argument("--val-crop", type=int, default=256)
    parser.add_argument("--val-max-sequences", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = train_swinir_x4(
        dataset_root=args.dataset_root,
        out=args.out,
        weights_url=args.weights_url,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        scale=args.scale,
        dwell_fraction=args.dwell_fraction,
        hr_crop=args.hr_crop,
        val_crop=args.val_crop,
        val_max_sequences=args.val_max_sequences,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
