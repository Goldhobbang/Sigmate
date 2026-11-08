"""DTW is a later extension. This class does not compute a distance."""

import numpy as np


class DtwAligner:
    def distance(self, left: np.ndarray, right: np.ndarray) -> float:
        raise NotImplementedError(
            "DTW 정렬은 설계 문서에만 있으며 구현되지 않았습니다. 거리를 계산하지 않습니다."
        )
