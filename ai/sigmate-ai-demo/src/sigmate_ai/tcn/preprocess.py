"""Extract labeled causal TCN features from local videos."""

import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mediapipe as mp
import numpy as np

DEMO_SRC = Path(__file__).resolve().parents[2]
if str(DEMO_SRC) not in sys.path:
    sys.path.insert(0, str(DEMO_SRC))

from sigmate_ai.model_asset import MODEL_PATH, MODEL_SHA256, matches_pin
from sigmate_ai.pose_session import load_runtime, make_landmarker
from sigmate_ai.tcn.dataset import file_sha256
from sigmate_ai.tcn.features import input_size, load_contract
from sigmate_ai.tcn.sampling import PoseSampler


def _read_annotations(path: Path, contract: dict) -> list[dict]:
    rows = []
    video_ids = set()
    digests = set()
    labels = contract["labels"]
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row["exercise"] != contract["exercise"]:
                raise ValueError("파일에는 설정과 동일한 운동만 포함해야 합니다.")
            for key in ("video_id", "subject_id", "camera_view", "source"):
                if not isinstance(row[key], str) or not row[key].strip() or row[key] != row[key].strip():
                    raise ValueError(f"{key}는 공백 없는 식별값이어야 합니다.")
            if row["video_id"] in video_ids:
                raise ValueError("video_id가 중복되었습니다.")
            video = (path.parent / row["video_path"]).resolve(strict=True)
            digest = file_sha256(video)
            if digest in digests:
                raise ValueError("동일한 영상 바이트가 이미 포함되어 있습니다.")
            previous_end = 0
            for interval in row["segments"]:
                start, end = interval["start_ms"], interval["end_ms"]
                if not (math.isfinite(end) and previous_end <= start < end):
                    raise ValueError("구간은 정렬되어야 하며 겹칠 수 없습니다.")
                if interval["phase"] not in labels or interval["annotation_source"] not in {"human", "expert_reviewed"}:
                    raise ValueError("계약 단계와 사람이 확인한 라벨 출처가 필요합니다.")
                previous_end = end
            if not previous_end:
                raise ValueError("최소 한 개의 단계 구간이 필요합니다.")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"라벨 {line_number}행: {exc}") from exc
        video_ids.add(row["video_id"])
        digests.add(digest)
        rows.append({**row, "video_path": video, "video_sha256": digest})
    if not rows:
        raise ValueError("라벨 파일에 영상이 없습니다.")
    return rows


def _extract(row: dict, contract: dict, runtime: dict, destination: Path) -> dict:
    capture = cv2.VideoCapture(str(row["video_path"]), cv2.CAP_FFMPEG)
    sampler = PoseSampler(contract)
    ticks, features, targets = [], [], []
    missing = np.full(input_size(contract), np.nan, dtype=np.float32)
    segments = iter(row["segments"])
    segment = next(segments)
    timestamp = None
    mp_timestamp = -1
    origin = None
    try:
        if not capture.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {row['video_id']}")
        with make_landmarker(MODEL_PATH, runtime, mp.tasks.vision.RunningMode.VIDEO) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                pts = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(pts):
                    raise ValueError(f"유효한 영상 타임스탬프가 없습니다: {row['video_id']}")
                if origin is None:
                    origin = pts
                timestamp = pts - origin
                next_mp_timestamp = max(mp_timestamp + 1, round(timestamp))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, next_mp_timestamp)
                mp_timestamp = next_mp_timestamp
                pose = result.pose_landmarks[0] if result.pose_landmarks else []
                world = result.pose_world_landmarks[0] if result.pose_world_landmarks else []
                for time_ms, window_frame in sampler.push(timestamp, pose, world):
                    while segment is not None and time_ms >= segment["end_ms"]:
                        segment = next(segments, None)
                    target = -1
                    if segment is not None and segment["start_ms"] <= time_ms:
                        target = contract["labels"].index(segment["phase"])
                    ticks.append(time_ms)
                    features.append(missing if window_frame is None else window_frame)
                    targets.append(target)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if timestamp is None or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"읽을 수 있는 영상 프레임 또는 FPS 정보가 없습니다: {row['video_id']}")
        if row["segments"][-1]["end_ms"] > timestamp + 1000 / fps + 1:
            raise ValueError(f"단계 라벨이 영상 길이를 초과합니다: {row['video_id']}")
    finally:
        capture.release()
    np.savez_compressed(destination, features=features, targets=targets, time_ms=ticks)
    valid = sum(bool(np.isfinite(item).all()) for item in features)
    return {"samples": len(ticks), "valid_samples": valid, "array_sha256": file_sha256(destination)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="시간 구간 라벨과 로컬 영상에서 TCN 입력을 생성합니다.")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="새로 만들 출력 디렉터리")
    args = parser.parse_args(argv)
    try:
        contract = load_contract(args.contract)
        if contract["label_scope"] != "frame":
            raise ValueError("전처리에는 프레임 단위 TCN 설정이 필요합니다.")
        if args.out.exists():
            raise ValueError("출력 디렉터리가 이미 있습니다. 새 경로를 지정하세요.")
        rows = _read_annotations(args.annotations, contract)
        if not matches_pin(MODEL_PATH):
            raise ValueError("고정된 Pose Landmarker 모델이 필요합니다. scripts/download_pose_model.py를 사용하세요.")
        runtime = load_runtime()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as temporary:
            stage = Path(temporary) / "processed"
            stage.mkdir()
            with (stage / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
                for index, row in enumerate(rows):
                    name = f"video-{index:06d}.npz"
                    stats = _extract(row, contract, runtime, stage / name)
                    record = {key: value for key, value in row.items() if key != "video_path"}
                    record.update(array_path=name, **stats)
                    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(f"{record['video_id']}: {stats['valid_samples']}/{stats['samples']} 유효")
            metadata = {"contract": contract, "pose_runtime": runtime, "pose_model_sha256": MODEL_SHA256}
            (stage / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            stage.rename(args.out)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as exc:
        print(f"전처리 실패: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
