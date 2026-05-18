from pathlib import Path

import numpy as np
from PIL import Image

from ldmvfi_cell.data.vimeo import collect_frame_paths
from ldmvfi_cell.sr.degradation import degrade_and_upscale


def load_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


class SRFramePairs:
    def __init__(
        self,
        frame_paths: list[str | Path],
        *,
        scale: int = 4,
        dwell_fraction: float = 0.25,
        seed: int = 23,
    ):
        self.frame_paths = [Path(path) for path in frame_paths]
        self.scale = scale
        self.dwell_fraction = dwell_fraction
        self.seed = seed

    @classmethod
    def from_vimeo_split(
        cls,
        dataset_root: str | Path,
        split: str,
        *,
        scale: int = 4,
        dwell_fraction: float = 0.25,
        seed: int = 23,
    ) -> "SRFramePairs":
        return cls(
            collect_frame_paths(dataset_root, split),
            scale=scale,
            dwell_fraction=dwell_fraction,
            seed=seed,
        )

    def __len__(self) -> int:
        return len(self.frame_paths)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        target = load_image(self.frame_paths[index])
        _, degraded = degrade_and_upscale(
            target,
            scale=self.scale,
            dwell_fraction=self.dwell_fraction,
            seed=self.seed + index,
        )
        if degraded.shape != target.shape:
            degraded = np.asarray(
                Image.fromarray(degraded).resize((target.shape[1], target.shape[0]), Image.Resampling.BICUBIC),
                dtype=np.uint8,
            )
        return degraded, target
