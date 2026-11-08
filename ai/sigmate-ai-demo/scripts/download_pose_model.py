"""Download the pinned pose_landmarker_lite bundle into models/ (gitignored)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sigmate_ai.model_asset import MODEL_PATH, ensure_model


def main() -> int:
    path = ensure_model(MODEL_PATH)
    print(f"model ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
