"""Static exercise catalog. This is product metadata, not a model prediction."""

from fastapi import APIRouter

router = APIRouter(prefix="/exercises", tags=["exercises"])


@router.get("")
def list_exercises() -> list[dict[str, str]]:
    return [
        {
            "id": "push_up",
            "name": "푸시업",
            "priority": "primary",
            "pose_analysis": "not_connected",
            "counter": "manual_only_in_app",
        },
        {
            "id": "squat",
            "name": "스쿼트",
            "priority": "extension",
            "pose_analysis": "not_connected",
            "counter": "manual_only_in_app",
        },
    ]
