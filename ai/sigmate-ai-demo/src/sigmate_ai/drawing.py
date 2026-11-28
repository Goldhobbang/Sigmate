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


def content_rect(frame):
    """Visible source area before annotations, excluding black letter/pillarboxes."""
    active=np.max(frame,axis=2)>18
    ys=np.flatnonzero(np.mean(active,axis=1)>.02)
    xs=np.flatnonzero(np.mean(active,axis=0)>.02)
    if not len(xs) or not len(ys):return (0,0,frame.shape[1],frame.shape[0])
    return (int(xs[0]),int(ys[0]),int(xs[-1]+1),int(ys[-1]+1))

def draw_status(frame: np.ndarray, lines: list[str], region=None) -> None:
    from PIL import Image, ImageDraw
    x0,y0,x1,y1=region or (0,0,frame.shape[1],frame.shape[0])
    font=load_font()
    size=max(12,min(22,(x1-x0)//18))
    if font is not None:font=font.font_variant(size=size)
    max_width=max(20,x1-x0-24)
    wrapped=[]
    for line in lines:
        current=""
        for ch in line:
            width=font.getlength(current+ch) if font else len(current+ch)*size*.6
            if width>max_width and current:wrapped.append(current);current=ch
            else:current+=ch
        wrapped.append(current)
    line_h=size+5
    wrapped=wrapped[:max(1,(y1-y0-20)//line_h)]
    bottom=min(y1-4,y0+12+line_h*len(wrapped))
    overlay=frame.copy()
    cv2.rectangle(overlay,(x0+4,y0+4),(x1-4,bottom),(10,15,22),-1)
    frame[:]=cv2.addWeighted(overlay,.78,frame,.22,0)
    if font is None:
        for i,line in enumerate(wrapped):
            cv2.putText(frame,line.encode("ascii","replace").decode(),(x0+10,y0+size+5+i*line_h),
                        cv2.FONT_HERSHEY_SIMPLEX,size/34,(250,250,250),1,cv2.LINE_AA)
        return
    image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    draw=ImageDraw.Draw(image)
    for i,line in enumerate(wrapped):draw.text((x0+10,y0+7+i*line_h),line,font=font,fill=(250,250,250))
    frame[:]=cv2.cvtColor(np.array(image),cv2.COLOR_RGB2BGR)


def font_warning() -> str | None:
    if load_font() is not None:
        return None
    if sys.platform == "win32":
        return "한글 폰트를 찾지 못했습니다. C:\\Windows\\Fonts\\malgun.ttf 를 확인하세요."
    return "한글 폰트를 찾지 못했습니다. 화면 글자는 ASCII로 대체됩니다."
