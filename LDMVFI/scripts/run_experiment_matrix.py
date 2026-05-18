import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def _run_cmd(cmd, cwd: Path):
    print("[run]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        raise RuntimeError(f"Command failed with code {proc.returncode}: {' '.join(cmd)}")


def _collect_summary(json_path: Path):
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    s = payload["summary"]
    return {
        "n": s["n"],
        "psnr_delta": s["psnr"]["delta_mean"],
        "ssim_delta": s["ssim"]["delta_mean"],
        "lpips_delta": s.get("lpips", {}).get("delta_mean", ""),
    }


def main():
    parser = argparse.ArgumentParser(description="Run E0-E3 evaluation matrix and summarize deltas vs linear.")
    parser.add_argument("--repo_root", type=str, default=".")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--config_e0", type=str, required=True)
    parser.add_argument("--ckpt_e0", type=str, required=True)
    parser.add_argument("--config_e1", type=str, default=None)
    parser.add_argument("--ckpt_e1", type=str, default=None)
    parser.add_argument("--config_e2", type=str, default=None)
    parser.add_argument("--ckpt_e2", type=str, default=None)
    parser.add_argument("--config_e3", type=str, default=None)
    parser.add_argument("--ckpt_e3", type=str, default=None)
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out_dir", type=str, default="experiment_matrix")
    parser.add_argument("--python_bin", type=str, default=sys.executable)
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        ("E0", args.config_e0, args.ckpt_e0),
        ("E1", args.config_e1, args.ckpt_e1),
        ("E2", args.config_e2, args.ckpt_e2),
        ("E3", args.config_e3, args.ckpt_e3),
    ]

    rows = []
    for exp_name, cfg, ckpt in experiments:
        if not cfg or not ckpt:
            print(f"[skip] {exp_name}: missing config/ckpt")
            continue
        out_json = out_dir / f"{exp_name}.json"
        cmd = [
            args.python_bin,
            "scripts/run_comparison.py",
            "--dataset_root",
            args.dataset_root,
            "--config",
            cfg,
            "--ckpt",
            ckpt,
            "--out_json",
            str(out_json),
            "--seed",
            str(args.seed),
            "--use_ddim",
            "--ddim_steps",
            str(args.ddim_steps),
            "--ddim_eta",
            str(args.ddim_eta),
        ]
        if args.max_samples is not None:
            cmd.extend(["--max_samples", str(args.max_samples)])
        _run_cmd(cmd, cwd=root)

        summary = _collect_summary(out_json)
        summary["experiment"] = exp_name
        summary["config"] = cfg
        summary["ckpt"] = ckpt
        rows.append(summary)

    rows = sorted(rows, key=lambda x: (x["ssim_delta"], x["psnr_delta"]), reverse=True)
    if not rows:
        raise RuntimeError("No experiments were run. Provide at least E0 config/ckpt.")

    out_csv = out_dir / "matrix_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Matrix complete. Best experiment:")
    print(rows[0])
    print(f"Wrote summary to {out_csv}")


if __name__ == "__main__":
    main()

