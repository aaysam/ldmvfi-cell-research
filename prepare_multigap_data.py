import argparse
import json
from pathlib import Path

from ldmvfi_cell.config import load_yaml
from ldmvfi_cell.data.multigap import MultigapConfig, create_multigap_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create Vimeo-style multi-gap triplets from TIFF stacks.")
    parser.add_argument("--config", type=Path, default=Path("configs/data/cell_multigap.yaml"))
    parser.add_argument("--tiff-glob", type=str)
    parser.add_argument("--output-base", type=Path)
    parser.add_argument("--gaps", type=int, nargs="+")
    parser.add_argument("--test-size", type=float)
    parser.add_argument("--seed", type=int)
    return parser


def config_from_args(args: argparse.Namespace) -> MultigapConfig:
    payload = load_yaml(args.config, forbid_absolute_paths=False)
    repo_root = args.config.resolve().parents[2]
    tiff_glob = args.tiff_glob or payload["source_tiff_glob"]
    if not Path(tiff_glob).is_absolute():
        tiff_glob = str(repo_root / tiff_glob)
    output_base = args.output_base or Path(payload["output_base"])
    if not output_base.is_absolute():
        output_base = repo_root / output_base
    return MultigapConfig(
        tiff_glob=tiff_glob,
        output_base=output_base,
        gaps=tuple(args.gaps or payload.get("gaps", [2, 5, 10, 20])),
        channel_clip_values=tuple(payload.get("channel_clip_values", [8000, 10000, 2000])),
        test_size=args.test_size if args.test_size is not None else float(payload.get("test_size", 0.15)),
        seed=args.seed if args.seed is not None else int(payload.get("seed", 42)),
        png_compress_level=int(payload.get("png_compress_level", 1)),
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = create_multigap_dataset(config_from_args(args))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
