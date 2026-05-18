import numpy as np
from cellpose import models

class CellposeSegmenter:
    def __init__(self, model_type: str = "cyto3", use_gpu: bool = True):
        if hasattr(models, "Cellpose"):
            self.model = models.Cellpose(model_type=model_type, gpu=use_gpu)
        elif hasattr(models, "CellposeModel"):
            self.model = models.CellposeModel(gpu=use_gpu, pretrained_model=model_type)

    def segment(self, image: np.ndarray, channels: list[int] | None = None) -> np.ndarray:
        result = self.model.eval(image, channels=channels or [0, 0])
        masks = result[0] if isinstance(result, tuple) else result
        return np.asarray(masks)

    def segment_with_diameter(self, image: np.ndarray, channels: list[int] | None = None) -> tuple[np.ndarray, float]:
        result = self.model.eval(image, channels=channels or [0, 0], diameter=None)
        masks = result[0] if isinstance(result, tuple) else result
        diameter = result[3] if isinstance(result, tuple) and len(result) > 3 else np.nan
        return np.asarray(masks, dtype=np.int32), float(np.asarray(diameter).mean())
