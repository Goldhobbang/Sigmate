"""Camera open, probe, and release helpers."""

import sys

import cv2


class CameraError(RuntimeError):
    pass


def _api_preference() -> int:
    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def open_camera(index: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index, _api_preference())
    if not capture.isOpened():
        capture.release()
        raise CameraError(
            f"카메라 {index} 를 열 수 없습니다. --list-cameras 로 인덱스를 확인하고, "
            "다른 프로그램이 카메라를 사용 중인지 확인하세요."
        )
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def list_cameras(limit: int = 6) -> list[int]:
    found: list[int] = []
    for index in range(limit):
        capture = cv2.VideoCapture(index, _api_preference())
        opened = capture.isOpened()
        if opened:
            found.append(index)
        capture.release()
    return found
