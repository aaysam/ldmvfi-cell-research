from dataclasses import dataclass
from pathlib import Path
from typing import Any
from contextlib import nullcontext
import sys

import numpy as np
from omegaconf import OmegaConf

import torch

@dataclass(frozen=True)
class LDMVFIConfig:
    config_path: Path
    checkpoint_path: Path
    repo_path: Path | None = None
    ddim_steps: int = 50
    ddim_eta: float = 0.0


def add_ldmvfi_path(path: str | Path | None) -> None:
    root = Path(path or "LDMVFI")
    if not root.exists() and Path("LDMVFI").exists():
        root = Path("LDMVFI")
    root = root.resolve()
    paths = [root, root / "deps/taming-transformers", root / "deps/CLIP"]
    for i, extra in enumerate(paths):
        if str(extra) not in sys.path:
            sys.path.insert(i, str(extra))


def _to_tensor_minus1_1(img: np.ndarray, device: Any):
    tensor = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)
    return tensor.permute(2, 0, 1).unsqueeze(0).to(device)


def _to_uint8_hwc(tensor) -> np.ndarray:
    arr = ((tensor.detach().cpu().numpy() + 1.0) * 127.5).clip(0, 255).round().astype(np.uint8)
    return np.transpose(arr, (1, 2, 0))


class LDMVFIInterpolator:
    def __init__(self, config: LDMVFIConfig, device: str | None = None):
        add_ldmvfi_path(config.repo_path)
        from ldm.util import instantiate_from_config

        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = OmegaConf.load(config.config_path)
        model = instantiate_from_config(cfg.model)
        ckpt = torch.load(config.checkpoint_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)
        self.model = model.to(self.device).eval()

    def interpolate_midpoint(self, prev_frame: np.ndarray, next_frame: np.ndarray) -> np.ndarray:
        from ldm.models.diffusion.ddim import DDIMSampler

        ema_ctx = self.model.ema_scope() if hasattr(self.model, "ema_scope") else nullcontext()
        with torch.no_grad(), ema_ctx:
            prev = _to_tensor_minus1_1(prev_frame, self.device)
            nxt = _to_tensor_minus1_1(next_frame, self.device)
            xc = {"prev_frame": prev, "next_frame": nxt}
            cond, phi_prev, phi_next = self.model.get_learned_conditioning(xc)
            if getattr(self.model, "use_phi_cross_attn", False):
                cond = {
                    "latent_cond": cond,
                    "phi_context": self.model._build_phi_crossattn_tokens(phi_prev, phi_next),
                }
            latent_cond = cond["latent_cond"] if isinstance(cond, dict) else cond
            shape = (self.model.channels, latent_cond.shape[-2], latent_cond.shape[-1])
            sampler = DDIMSampler(self.model)
            z, _ = sampler.sample(
                S=self.config.ddim_steps,
                batch_size=1,
                shape=shape,
                conditioning=cond,
                eta=self.config.ddim_eta,
                verbose=False,
            )
            pred = self.model.decode_first_stage(z, xc, phi_prev, phi_next)[0]
            return _to_uint8_hwc(pred)
