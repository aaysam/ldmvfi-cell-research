import argparse
from pathlib import Path

from ldmvfi_tools.comparison_eval import run_comparison


def main():
    parser = argparse.ArgumentParser(description="Deterministic Linear vs LDMVFI comparison.")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--use_ddim", action="store_true")
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--no_lpips", action="store_true")
    args = parser.parse_args()

    payload = run_comparison(
        dataset_root=Path(args.dataset_root),
        config_path=Path(args.config),
        ckpt_path=Path(args.ckpt),
        out_json=Path(args.out_json),
        seed=args.seed,
        max_samples=args.max_samples,
        use_ddim=args.use_ddim,
        ddim_steps=args.ddim_steps,
        ddim_eta=args.ddim_eta,
        compute_lpips=not args.no_lpips,
    )

    print("Comparison complete.")
    print(payload["summary"])


if __name__ == "__main__":
    main()

