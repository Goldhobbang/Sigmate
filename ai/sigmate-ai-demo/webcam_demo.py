"""MM-Fit reference coach with video recording; legacy rule mode remains available."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sigmate_ai.capture import CameraError, list_cameras, open_camera
from sigmate_ai.counting import RepCounter
from sigmate_ai.drawing import draw_landmarks, draw_status, font_warning
from sigmate_ai.exercises import EXERCISES
from sigmate_ai.model_asset import ensure_model

DEMO_ROOT = Path(__file__).resolve().parent
from sigmate_ai.pose_session import load_runtime, make_landmarker


def _quiet_opencv() -> None:
    logging_module = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging_module is not None and hasattr(logging_module, "setLogLevel"):
        level = getattr(logging_module, "LOG_LEVEL_ERROR", None)
        if level is not None:
            logging_module.setLogLevel(level)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sigmate MM-Fit 모범 대조 코치")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--exercise", choices=tuple(EXERCISES), default="push_up")
    parser.add_argument("--counter", choices=["rule", "tcn", "stgcn", "dtw"], default="dtw")
    parser.add_argument("--self-check", action="store_true")
    from sigmate_ai.coach.video import add_arguments
    add_arguments(parser, DEMO_ROOT)
    return parser.parse_args(argv)


def _reject_unavailable_counter(name: str) -> int | None:
    if name == "rule":
        return None
    if name == "tcn":
        print("TCN 체크포인트가 없습니다. TCN을 사용할 수 있다고 표시하지 않고 종료합니다.", file=sys.stderr)
    elif name == "stgcn":
        print("ST-GCN은 구현되지 않았습니다.", file=sys.stderr)
    else:
        print("DTW는 구현되지 않았습니다.", file=sys.stderr)
    return 2


def _overlay(exercise: str, decision, fps: float | None) -> list[str]:
    angle_text = " ".join(f"{name}:{value:.0f}" for name, value in decision.angles.items()) or "-"
    fps_text = f"{fps:.1f}" if fps is not None else "-"
    return [
        f"운동 {exercise}  카운터 규칙 기반  TCN 사용 안 함",
        f"반복 {decision.repetitions}  상태 {decision.counter_state}  구간 {decision.phase.value if decision.phase else '-'}",
        f"측정 FPS {fps_text}  가시성 최소 {decision.min_visibility:.2f}  좌표 {decision.coordinate_space}",
        f"각도 {angle_text}",
        decision.feedback,
        "q 종료  r 초기화  1 푸시업  2 스쿼트",
    ]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _quiet_opencv()
    if args.self_check:
        from sigmate_ai.self_check import run

        return run()
    if args.list_cameras:
        found = list_cameras()
        print("cameras=" + (",".join(str(index) for index in found) if found else "none"))
        return 0
    if args.counter == "dtw" or args.source is not None or args.pose_replay is not None:
        if args.counter != "dtw":
            print("--source/--pose-replay requires --counter dtw", file=sys.stderr)
            return 2
        from sigmate_ai.coach.video import run
        try:
            return run(args)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    rejected = _reject_unavailable_counter(args.counter)
    if rejected is not None:
        return rejected

    runtime = load_runtime()
    exercise = args.exercise
    counter = RepCounter(confirm_frames=int(runtime["confirm_frames"]))
    capture = None
    landmarker = None
    try:
        model_path = ensure_model()
        capture = open_camera(args.camera)
        landmarker = make_landmarker(model_path, runtime, mp.tasks.vision.RunningMode.VIDEO)
        warning = font_warning()
        if warning:
            print(warning, file=sys.stderr)
        connections = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
        started = time.perf_counter()
        last_timestamp = 0
        previous_tick = time.perf_counter()
        fps = None
        read_failures = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= 30:
                    print("카메라 프레임을 읽지 못해 종료합니다.", file=sys.stderr)
                    return 1
                continue
            read_failures = 0
            timestamp = max(last_timestamp + 1, int((time.perf_counter() - started) * 1000))
            last_timestamp = timestamp
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, timestamp)
            poses = result.pose_landmarks or []
            if poses:
                world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
                decision = EXERCISES[exercise](poses[0], world, counter, runtime)
                draw_landmarks(frame, poses[0], connections, float(runtime["min_landmark_visibility"]))
            else:
                decision = EXERCISES[exercise]([], [], counter, runtime)
            now = time.perf_counter()
            elapsed = now - previous_tick
            previous_tick = now
            if elapsed > 0:
                instant = 1.0 / elapsed
                fps = instant if fps is None else fps * 0.9 + instant * 0.1
            draw_status(frame, _overlay(exercise, decision, fps))
            cv2.imshow("Sigmate pose-only", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key == ord("r"):
                counter.reset()
            elif key == ord("1"):
                exercise = "push_up"
                counter.reset()
            elif key == ord("2"):
                exercise = "squat"
                counter.reset()
    except CameraError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if capture is not None:
            capture.release()
        if landmarker is not None:
            landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
