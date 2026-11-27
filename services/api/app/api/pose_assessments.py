"""Run clip-level exercise assessment using repository model packages."""

import asyncio
from functools import lru_cache
import json
import logging
import math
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
    / "ai" / "sigmate-ai-demo" / "jupyter" / "improved-models"
)
MAX_BYTES = 20 * 1024 * 1024
MAX_SECONDS = 20
MODEL_DIR = RUNTIME / "sigmate_models_improved_v1"
assessment_slot = asyncio.Semaphore(1)


def model_available(exercise: Exercise) -> bool:
    try:
        contract = json.loads((MODEL_DIR / f"{exercise}_contract.json").read_text(encoding="utf-8"))
        weight = Path(contract["model_file"])
        return (
            contract["exercise"] == exercise
            and contract["labels"] == ["bad", "good"]
            and contract["pose_selection"] == "lite-area-iou-v2"
            and contract["pose_model"] == "pose_landmarker_lite.task"
            and (RUNTIME / "pose_landmarker_lite.task").is_file()
            and weight == Path(weight.name)
            and (MODEL_DIR / weight).is_file()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


@lru_cache(maxsize=2)
def load_model(exercise: Exercise):
    # This package also runs directly from Jupyter and uses sibling imports.
    runtime_path = str(RUNTIME)
    if runtime_path not in sys.path:
        sys.path.insert(0, runtime_path)
    from sigmate_quality_runtime_improved import QualityModel

    return QualityModel(MODEL_DIR, exercises=(exercise,))


def assess_clip(exercise: Exercise, video_path: Path) -> dict:
    try:
        model = load_model(exercise)
    except Exception as error:
        logger.exception("Could not load the %s pose model", exercise)
        raise AppError(503, "pose_model_unavailable", "자세 평가 모델을 불러오지 못했습니다.") from error

    try:
        result = model.analyze_video(
            video_path,
            exercise=exercise,
            work_dir=video_path.parent,
            max_seconds=MAX_SECONDS,
        )
        model_score = result.get("score_good")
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
) -> dict:
    if not model_available(exercise):
        raise AppError(503, "pose_model_unavailable", "이 운동의 자세 평가 모델이 설치되지 않았습니다.")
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
