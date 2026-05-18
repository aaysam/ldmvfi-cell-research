import argparse
import json
from pathlib import Path

from ldmvfi_cell.evaluation.segmentation_comparison import run_segmentation_comparison_from_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run interpolation vs SR segmentation comparison.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/segmentation_comparison.yaml"))
    args = parser.parse_args(argv)
    payload = run_segmentation_comparison_from_config(args.config)
    print(json.dumps(payload.get("summary", payload), indent=2))


if __name__ == "__main__":
    main()
