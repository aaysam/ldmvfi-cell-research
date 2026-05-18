import argparse
import csv
from pathlib import Path

from ldmvfi_tools.comparison_eval import run_comparison


def parse_csv_ints(text: str):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_floats(text: str):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="DDIM sampler ablation against linear interpolation.")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="ablation_results")
    parser.add_argument("--steps", type=str, default="20,50,100,200")
    parser.add_argument("--etas", type=str, default="0.0,0.3,1.0")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--no_lpips", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for steps in parse_csv_ints(args.steps):
        for eta in parse_csv_floats(args.etas):
            tag = f"steps{steps}_eta{eta:.2f}".replace(".", "p")
            out_json = out_dir / f"{tag}.json"
            payload = run_comparison(
                dataset_root=Path(args.dataset_root),
                config_path=Path(args.config),
                ckpt_path=Path(args.ckpt),
                out_json=out_json,
                seed=args.seed,
                max_samples=args.max_samples,
                use_ddim=True,
                ddim_steps=steps,
                ddim_eta=eta,
                compute_lpips=not args.no_lpips,
            )
            s = payload["summary"]
            lp = s.get("lpips", {})
            rows.append(
                {
                    "steps": steps,
                    "eta": eta,
                    "n": s["n"],
                    "delta_psnr": s["psnr"]["delta_mean"],
                    "delta_ssim": s["ssim"]["delta_mean"],
                    "delta_lpips": lp.get("delta_mean", ""),
                    "runtime_ms_mean": s["runtime_ms_mean"],
                    "json_path": str(out_json),
                }
            )
            print(f"[done] {tag}: delta_ssim={s['ssim']['delta_mean']:.6f} delta_psnr={s['psnr']['delta_mean']:.6f}")

    rows_sorted = sorted(rows, key=lambda r: (r["delta_ssim"], r["delta_psnr"]), reverse=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        writer.writeheader()
        writer.writerows(rows_sorted)

    best = rows_sorted[0]
    print("Best settings:")
    print(best)


if __name__ == "__main__":
    main()

