"""Skeleton overlay. Korean text uses a system font when one is installed."""

import os
import sys

import cv2
import numpy as np

_FONT = None
_FONT_LOOKED_UP = False


def _font_candidates() -> list[str]:
    env = os.environ.get("SIGMATE_FONT")
    candidates = [
        env,
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\malgunbd.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    ]
    return [path for path in candidates if path]


def load_font(size: int = 22):
    global _FONT, _FONT_LOOKED_UP
    if _FONT_LOOKED_UP:
        return _FONT
    _FONT_LOOKED_UP = True
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for path in _font_candidates():
        if os.path.isfile(path):
            try:
                _FONT = ImageFont.truetype(path, size=size)
                return _FONT
            except OSError:
                continue
    return None


def draw_landmarks(frame: np.ndarray, landmarks, connections, min_visibility: float) -> None:
    height, width = frame.shape[:2]
    points: list[tuple[int, int, float]] = []
    for landmark in landmarks:
        visibility = getattr(landmark, "visibility", 0.0) or 0.0
        x = int(max(0, min(width - 1, landmark.x * width)))
        y = int(max(0, min(height - 1, landmark.y * height)))
        points.append((x, y, float(visibility)))
    for connection in connections:
        start = points[connection.start]
        end = points[connection.end]
        if start[2] < min_visibility or end[2] < min_visibility:
            continue
        cv2.line(frame, (start[0], start[1]), (end[0], end[1]), (46, 120, 112), 2, cv2.LINE_AA)
    for x, y, visibility in points:
        color = (20, 70, 70) if visibility >= min_visibility else (170, 170, 170)
        cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)


def draw_status(frame: np.ndarray, lines: list[str]) -> None:
    font = load_font()
    if font is None:
        y = 28
        for line in lines:
            ascii_line = line.encode("ascii", "replace").decode("ascii")
            cv2.putText(frame, ascii_line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 30, 30), 2, cv2.LINE_AA)
            y += 24
        return
    from PIL import Image, ImageDraw

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    y = 12
    for line in lines:
        draw.text((16, y), line, font=font, fill=(20, 32, 32))
        y += 26
    frame[:] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def font_warning() -> str | None:
    if load_font() is not None:
        return None
    if sys.platform == "win32":
        return "한글 폰트를 찾지 못했습니다. C:\\Windows\\Fonts\\malgun.ttf 를 확인하세요."
    return "한글 폰트를 찾지 못했습니다. 화면 글자는 ASCII로 대체됩니다."
