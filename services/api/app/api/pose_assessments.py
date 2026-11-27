"""Run clip-level exercise assessment using repository model packages."""

import asyncio
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request
from starlette.concurrency import run_in_threadpool

from app.core.errors import AppError

router = APIRouter(prefix="/pose-assessments", tags=["pose assessments"])
logger = logging.getLogger(__name__)
Exercise = Literal["push_up", "squat"]
RUNTIME = (
    Path(__file__).resolve().parents[4]
    / "ai" / "sigmate-ai-demo" / "jupyter" / "repetition-analysis"
)
MAX_BYTES = 20 * 1024 * 1024
MAX_SECONDS = 20
assessment_slot = asyncio.Semaphore(1)


def squat_model_dir() -> Path:
    default = RUNTIME / "sigmate_models_v2"
    return Path(os.environ.get("SIGMATE_SQUAT_MODEL_DIR", str(default)))


def model_available(exercise: Exercise) -> bool:
    if not (RUNTIME / "pose_landmarker_lite.task").is_file():
        return False
    if exercise == "push_up":
        model_dir = RUNTIME / "sigmate_pushup_side_v1"
        return all((model_dir / name).is_file() for name in ("contract.json", "push_up_side.joblib"))
    model_dir = squat_model_dir()
    try:
        contract = json.loads((model_dir / "squat_contract.json").read_text(encoding="utf-8"))
        weight = Path(contract["model_file"])
        return (
            contract["schema_version"] == "sigmate-quality-v2"
            and contract["exercise"] == "squat"
            and weight == Path(weight.name)
            and (model_dir / weight).is_file()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


@lru_cache(maxsize=2)
def load_model(exercise: Exercise):
    # The training package uses sibling imports and also runs directly from Jupyter.
    runtime_path = str(RUNTIME)
    if runtime_path not in sys.path:
        sys.path.insert(0, runtime_path)
    if exercise == "push_up":
        from sigmate_pushup_side_runtime import SideQualityModel

        return SideQualityModel()
    from sigmate_quality_runtime_v2 import QualityModel

    return QualityModel(squat_model_dir(), exercises=("squat",))


def assess_clip(exercise: Exercise, video_path: Path) -> dict:
    try:
        model = load_model(exercise)
    except Exception as error:
        logger.exception("Could not load the %s pose model", exercise)
        raise AppError(503, "pose_model_unavailable", "자세 평가 모델을 불러오지 못했습니다.") from error

    try:
        if exercise == "push_up":
            result = model.analyze_video(
                video_path, view="side", work_dir=video_path.parent, max_seconds=MAX_SECONDS
            )
            model_score = result.get("score_good")
        else:
            result = model.analyze_video(
                video_path,
                exercise=exercise,
                work_dir=video_path.parent,
                pose_model=RUNTIME / "pose_landmarker_lite.task",
                max_seconds=MAX_SECONDS,
            )
            model_score = result.get("probability_good")
    except ValueError as error:
        raise AppError(
            422,
            "invalid_video",
            "영상을 분석할 수 없습니다. 15 FPS 이상, 3~20초 길이의 영상인지 확인해 주세요.",
        ) from error
    except (ImportError, OSError, RuntimeError) as error:
        logger.exception("Could not run the %s pose model", exercise)
        raise AppError(503, "pose_runtime_unavailable", "서버가 영상 분석을 실행하지 못했습니다.") from error

    status = result["status"]
    score = None
    if status != "unable_to_assess":
        if model_score is None or not math.isfinite(model_score) or not 0 <= model_score <= 1:
            raise AppError(503, "invalid_pose_score", "모델 점수를 읽을 수 없습니다.")
        score = round(model_score * 100)

    return {
        "exercise": exercise,
        "status": status,
        "score": score,
        "feedback": result["feedback"],
        "model_version": result["model_version"],
    }


@router.get("/{exercise}")
def assessment_availability(exercise: Exercise) -> dict[str, bool]:
    return {"available": model_available(exercise)}


@router.post("/{exercise}")
async def create_assessment(
    exercise: Exercise,
    request: Request,
    video_format: Annotated[Literal["mp4", "mov", "webm"], Query(alias="format")],
    side_view: bool = False,
) -> dict:
    if not model_available(exercise):
        raise AppError(503, "pose_model_unavailable", "이 운동의 자세 평가 모델이 설치되지 않았습니다.")
    if exercise == "push_up" and not side_view:
        raise AppError(422, "side_view_required", "푸시업 영상을 측면에서 촬영했는지 확인해 주세요.")
    if request.headers.get("content-type", "").partition(";")[0].strip() != "application/octet-stream":
        raise AppError(415, "invalid_content_type", "영상 파일을 선택해 주세요.")
    if assessment_slot.locked():
        raise AppError(429, "pose_assessment_busy", "다른 영상을 분석 중입니다. 잠시 뒤 다시 시도해 주세요.")

    async with assessment_slot:
        with TemporaryDirectory(prefix="sigmate-assessment-") as temp:
            video_path = Path(temp) / f"clip.{video_format}"
            received = 0
            with video_path.open("wb") as video:
                try:
                    async with asyncio.timeout(30):
                        async for chunk in request.stream():
                            received += len(chunk)
                            if received > MAX_BYTES:
                                raise AppError(413, "video_too_large", "영상은 20 MB 이하여야 합니다.")
                            video.write(chunk)
                except TimeoutError as error:
                    raise AppError(408, "upload_timeout", "영상 업로드 시간이 초과됐습니다.") from error
            if not received:
                raise AppError(422, "empty_video", "영상 파일이 비어 있습니다.")
            return await run_in_threadpool(assess_clip, exercise, video_path)
