import argparse
import json
from pathlib import Path

from ldmvfi_cell.evaluation.interpolation import run_interpolation_comparison
from ldmvfi_cell.ldmvfi import LDMVFIConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare midpoint interpolation against linear baseline.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--method", choices=["linear", "ldmvfi"], default="linear")
    parser.add_argument("--split", default="sep_testlist.txt")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/interpolation/comparison.json"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/interpolation/metrics_per_frame.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/interpolation/figures"))
    parser.add_argument("--max-figures", type=int, default=4)
    parser.add_argument("--lpips", action="store_true", help="Add LPIPS when the optional lpips package is installed.")
    parser.add_argument("--ldmvfi-config", type=Path)
    parser.add_argument("--ldmvfi-checkpoint", type=Path)
    parser.add_argument("--ldmvfi-root", type=Path)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--ddim-eta", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    ldmvfi_config = None
    if args.method == "ldmvfi":
        if args.ldmvfi_config is None or args.ldmvfi_checkpoint is None:
            raise SystemExit("--ldmvfi-config and --ldmvfi-checkpoint are required for LDMVFI")
        ldmvfi_config = LDMVFIConfig(
            config_path=args.ldmvfi_config,
            checkpoint_path=args.ldmvfi_checkpoint,
            repo_path=args.ldmvfi_root,
            ddim_steps=args.ddim_steps,
            ddim_eta=args.ddim_eta,
        )
    payload = run_interpolation_comparison(
        args.dataset_root,
        method=args.method,
        split=args.split,
        max_samples=args.max_samples,
        out_json=args.out_json,
        out_csv=args.out_csv,
        figures_dir=args.figures_dir,
        max_figures=args.max_figures,
        include_lpips=args.lpips,
        ldmvfi_config=ldmvfi_config,
    )
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
