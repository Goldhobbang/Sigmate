"""ST-GCN is a later extension. There is no graph convolution in this build."""

import numpy as np


class StgcnEncoder:
    def encode(self, windows: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "ST-GCN은 설계 문서에만 있으며 구현되지 않았습니다. 인코딩을 수행하지 않습니다."
        )
