import argparse
import json
from pathlib import Path

from ldmvfi_cell.sr.care import train_care_x4


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train CARE-style x4 restoration model.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/sr/care_unet_cell_sr_x4.pt"))
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--dwell-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--val-max-frames", type=int, default=9)
    args = parser.parse_args(argv)

    summary = train_care_x4(
        dataset_root=args.dataset_root,
        out=args.out,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        scale=args.scale,
        dwell_fraction=args.dwell_fraction,
        seed=args.seed,
        val_max_frames=args.val_max_frames,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
