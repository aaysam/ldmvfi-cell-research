import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config
from main import DataModuleFromConfig


def _load_state_dict_for_check(model, ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return len(missing), len(unexpected)


def main():
    parser = argparse.ArgumentParser(description="Fail-fast preflight checks for LDMVFI training.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--max_missing_keys", type=int, default=0)
    parser.add_argument("--max_unexpected_keys", type=int, default=1000)
    parser.add_argument("--batch_size_override", type=int, default=None)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = OmegaConf.load(args.config)
    if args.batch_size_override is not None:
        cfg.data.params.batch_size = int(args.batch_size_override)
    cfg.data.params.num_workers = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[preflight] device={device}")

    # Dataset readability and batch schema
    data = instantiate_from_config(cfg.data)
    if not isinstance(data, DataModuleFromConfig):
        raise TypeError(f"Unexpected data module type: {type(data)}")
    data.prepare_data()
    data.setup()
    train_loader = data.train_dataloader()
    batch = next(iter(train_loader))
    for key in ("image", "prev_frame", "next_frame"):
        if key not in batch:
            raise KeyError(f"Missing required batch key: {key}")
        x = batch[key]
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"Expected HWC batch for {key}, got shape={x.shape}")
        min_v, max_v = float(x.min()), float(x.max())
        if min_v < -1.05 or max_v > 1.05:
            raise ValueError(f"Unexpected value range for {key}: [{min_v:.4f}, {max_v:.4f}]")
        print(f"[preflight] {key}: shape={tuple(x.shape)}, range=[{min_v:.4f}, {max_v:.4f}]")
        batch[key] = x.to(device)

    # Model build and checkpoint compatibility
    model = instantiate_from_config(cfg.model).to(device)
    if args.ckpt:
        missing, unexpected = _load_state_dict_for_check(model, Path(args.ckpt))
        print(f"[preflight] checkpoint check: missing={missing}, unexpected={unexpected}")
        if missing > args.max_missing_keys:
            raise RuntimeError(
                f"Too many missing keys while loading checkpoint: {missing} > {args.max_missing_keys}"
            )
        if unexpected > args.max_unexpected_keys:
            raise RuntimeError(
                f"Too many unexpected keys while loading checkpoint: {unexpected} > {args.max_unexpected_keys}"
            )

    # One forward/backward step
    model.train()
    model.zero_grad(set_to_none=True)
    loss_tuple = model.shared_step(batch)
    loss = loss_tuple[0] if isinstance(loss_tuple, (tuple, list)) else loss_tuple
    if not torch.isfinite(loss):
        raise RuntimeError(f"Loss is not finite: {float(loss)}")
    loss.backward()
    grad_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            grad_norm += float(torch.norm(p.grad.detach(), p=2).item())
    print(f"[preflight] backward ok, loss={float(loss):.6f}, grad_norm_sum={grad_norm:.6f}")

    # One short inference pass
    model.eval()
    with torch.no_grad():
        z, c, _, _, xc, phi_prev, phi_next = model.get_input(
            batch,
            model.first_stage_key,
            return_first_stage_outputs=True,
            force_c_encode=True,
            return_original_cond=True,
            return_phi=True,
            bs=1,
        )
        sampler = DDIMSampler(model)
        shape = (model.channels, z.shape[-2], z.shape[-1])
        samples, _ = sampler.sample(S=5, batch_size=1, shape=shape, conditioning=c, eta=0.0, verbose=False)
        x_pred = model.decode_first_stage(samples, xc, phi_prev, phi_next)
        if x_pred.shape[0] != 1:
            raise RuntimeError(f"Unexpected inference batch size: {x_pred.shape}")
        if not torch.isfinite(x_pred).all():
            raise RuntimeError("Non-finite values in decoded inference output.")
        print(f"[preflight] inference ok, pred_shape={tuple(x_pred.shape)}")

    print("[preflight] all checks passed.")


if __name__ == "__main__":
    main()

