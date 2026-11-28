"""Sigmate pose-only and trained TCN webcam demo."""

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
from sigmate_ai.model_asset import DEMO_ROOT, ensure_model
from sigmate_ai.pose_session import load_runtime, make_landmarker


def _quiet_opencv() -> None:
    logging_module = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging_module is not None and hasattr(logging_module, "setLogLevel"):
        level = getattr(logging_module, "LOG_LEVEL_ERROR", None)
        if level is not None:
            logging_module.setLogLevel(level)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sigmate 웹캠 데모")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--exercise", choices=tuple(EXERCISES), default="push_up")
    parser.add_argument("--counter", choices=["rule", "tcn", "stgcn", "dtw"], default="rule")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEMO_ROOT / "checkpoints")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args(argv)


def _live_counter(args, exercise: str, runtime: dict):
    if args.counter != "tcn":
        return None
    model_name = "pushup" if exercise == "push_up" else exercise
    checkpoint = args.checkpoint_dir / f"tcn-{model_name}-v2.pt"
    try:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        from sigmate_ai.tcn.inference import LiveTCN

        contract = DEMO_ROOT / "configs" / f"tcn_{model_name}_v2.json"
        return LiveTCN(contract, checkpoint, runtime)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"{exercise}: pose-only 모드로 실행합니다. TCN 로드 실패: {exc}", file=sys.stderr)
        return None


def _overlay(exercise: str, decision, fps: float | None, pose_ms: float, live, prediction) -> list[str]:
    angle_text = " ".join(f"{name}:{value:.0f}" for name, value in decision.angles.items()) or "-"
    fps_text = f"{fps:.1f}" if fps is not None else "-"
    if live is None:
        mode = "Pose-only / 규칙 기반"
        stats = f"반복 {decision.repetitions}  구간 {decision.phase.value if decision.stable and decision.phase else '-'}"
    else:
        mode = live.contract["model_version"]
        label = prediction.label if prediction and prediction.label else "대기"
        stats = f"반복 {live.repetitions}  구간 {label}"
        if prediction:
            stats += f"  모델 확률 {prediction.probability:.2f}  TCN {prediction.latency_ms:.1f} ms"
    return [
        f"운동 {exercise}  {mode}",
        stats,
        f"측정 FPS {fps_text}  가시성 최소 {decision.min_visibility:.2f}  좌표 {decision.coordinate_space}",
        f"각도 {angle_text}  Pose {pose_ms:.1f} ms",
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
    if args.counter in {"stgcn", "dtw"}:
        print(f"{args.counter} 모드는 구현되지 않았습니다.", file=sys.stderr)
        return 2

    runtime = load_runtime()
    exercise = args.exercise
    counter = RepCounter(confirm_frames=int(runtime["confirm_frames"]))
    live = _live_counter(args, exercise, runtime)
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
            pose_started = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, timestamp)
            pose_ms = (time.perf_counter() - pose_started) * 1000
            poses = result.pose_landmarks or []
            world = result.pose_world_landmarks[0] if result.pose_world_landmarks else []
            if poses:
                decision = EXERCISES[exercise](poses[0], world, counter, runtime)
                draw_landmarks(frame, poses[0], connections, float(runtime["min_landmark_visibility"]))
            else:
                decision = EXERCISES[exercise]([], [], counter, runtime)
            prediction = live.update(timestamp, poses[0] if poses else [], world) if live else None
            now = time.perf_counter()
            elapsed = now - previous_tick
            previous_tick = now
            if elapsed > 0:
                instant = 1.0 / elapsed
                fps = instant if fps is None else fps * 0.9 + instant * 0.1
            draw_status(frame, _overlay(exercise, decision, fps, pose_ms, live, prediction))
            cv2.imshow("Sigmate", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return 0
            if key in (ord("r"), ord("R")):
                counter.reset()
                if live:
                    live.reset()
            elif key in (ord("1"), ord("2")):
                exercise = "push_up" if key == ord("1") else "squat"
                live = _live_counter(args, exercise, runtime)
                counter.reset()
    except CameraError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"웹캠 분석을 시작하거나 계속할 수 없습니다: {exc}", file=sys.stderr)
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
