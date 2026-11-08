"""Rule-based push-up and squat phases.

World landmarks are preferred for the angle. Visibility and presence gates use
the normalized image landmarks. Nothing here loads or scores a TCN.
"""

from dataclasses import dataclass

import numpy as np

from sigmate_ai.counting import AngleGate, Phase, RepCounter, observe_phase
from sigmate_ai.geometry import angle_degrees
from sigmate_ai.landmarks import Joint


@dataclass(frozen=True)
class FrameDecision:
    stable: bool
    phase: Phase | None
    feedback: str
    angles: dict[str, float]
    min_visibility: float
    coordinate_space: str
    counter_state: str
    repetitions: int


def _visibility(landmark) -> float:
    value = getattr(landmark, "visibility", None)
    return float(value) if value is not None else 0.0


def _presence(landmark) -> float:
    value = getattr(landmark, "presence", None)
    return float(value) if value is not None else 0.0


def _usable(landmark, min_visibility: float, min_presence: float) -> bool:
    return _visibility(landmark) >= min_visibility and _presence(landmark) >= min_presence


def _xyz(landmark) -> np.ndarray:
    return np.array([landmark.x, landmark.y, landmark.z], dtype=np.float64)


def _side_angle(image, world, triplet: tuple[Joint, Joint, Joint], min_visibility: float, min_presence: float):
    if any(not _usable(image[index], min_visibility, min_presence) for index in triplet):
        return None
    source = world if world is not None and len(world) == 33 else image
    points = [_xyz(source[index]) for index in triplet]
    return angle_degrees(points[0], points[1], points[2])


def _choose_angle(left: float | None, right: float | None, disagreement: float):
    if left is None and right is None:
        return None, False
    if left is None or right is None:
        return left if left is not None else right, True
    if abs(left - right) > disagreement:
        return None, False
    return (left + right) / 2.0, True


def _decision(
    *,
    exercise: str,
    image,
    world,
    counter: RepCounter,
    gate: AngleGate,
    chains: tuple[tuple[Joint, Joint, Joint], tuple[Joint, Joint, Joint]],
    runtime: dict,
    extra_note: str | None,
) -> FrameDecision:
    min_visibility = float(runtime["min_landmark_visibility"])
    min_presence = float(runtime["min_landmark_presence"])
    disagreement = float(runtime["angle_disagreement_degrees"])
    left = _side_angle(image, world, chains[0], min_visibility, min_presence)
    right = _side_angle(image, world, chains[1], min_visibility, min_presence)
    angle, sides_ok = _choose_angle(left, right, disagreement)
    visibilities = []
    for chain, side_angle in ((chains[0], left), (chains[1], right)):
        if side_angle is None:
            continue
        visibilities.extend(_visibility(image[index]) for index in chain)
    min_vis = min(visibilities) if visibilities else 0.0
    coordinate_space = "world_meters" if world is not None and len(world) == 33 else "image_normalized"
    stable = sides_ok and angle is not None
    observed = observe_phase(angle, gate, counter.phase) if stable else None
    state = counter.update(stable=stable, observed=observed)
    angles: dict[str, float] = {}
    if left is not None:
        angles["left"] = left
    if right is not None:
        angles["right"] = right
    if angle is not None and stable:
        angles["used"] = angle
    if state == "withheld" or not stable:
        feedback = "검출이 불안정합니다. 횟수와 자세 피드백을 보류합니다."
    elif counter.phase is Phase.FLEXED:
        feedback = f"규칙 기반: {exercise} 굽힌 구간"
    elif counter.phase is Phase.EXTENDED:
        feedback = f"규칙 기반: {exercise} 편 구간"
    else:
        feedback = "규칙 기반: 구간을 아직 확정하지 않았습니다."
    if extra_note and state != "withheld":
        feedback = f"{feedback} {extra_note}"
    return FrameDecision(
        stable=stable,
        phase=counter.phase,
        feedback=feedback,
        angles=angles,
        min_visibility=min_vis,
        coordinate_space=coordinate_space,
        counter_state=state,
        repetitions=counter.repetitions,
    )


def _body_line_note(image, world, runtime: dict) -> str | None:
    limit = float(runtime["body_line_note_below_degrees"])
    min_visibility = float(runtime["min_landmark_visibility"])
    min_presence = float(runtime["min_landmark_presence"])
    chains = (
        (Joint.LEFT_SHOULDER, Joint.LEFT_HIP, Joint.LEFT_ANKLE),
        (Joint.RIGHT_SHOULDER, Joint.RIGHT_HIP, Joint.RIGHT_ANKLE),
    )
    angles = [
        _side_angle(image, world, chain, min_visibility, min_presence)
        for chain in chains
    ]
    usable = [angle for angle in angles if angle is not None]
    if not usable:
        return None
    smallest = min(usable)
    if smallest < limit:
        return (
            f"규칙 기반 추정: 어깨-엉덩이-발목 각 {smallest:.0f}도. "
            "단일 카메라 추정이며 진단이 아닙니다."
        )
    return None


def _absent(counter: RepCounter) -> FrameDecision:
    state = counter.update(stable=False, observed=None)
    return FrameDecision(
        stable=False,
        phase=counter.phase,
        feedback="사람이 안정적으로 검출되지 않아 횟수와 피드백을 보류합니다.",
        angles={},
        min_visibility=0.0,
        coordinate_space="none",
        counter_state=state,
        repetitions=counter.repetitions,
    )


def update_push_up(image, world, counter: RepCounter, runtime: dict) -> FrameDecision:
    if image is None or len(image) != 33:
        return _absent(counter)
    gate = AngleGate(**runtime["push_up"])
    note = _body_line_note(image, world, runtime)
    return _decision(
        exercise="푸시업",
        image=image,
        world=world,
        counter=counter,
        gate=gate,
        chains=(
            (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
            (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
        ),
        runtime=runtime,
        extra_note=note,
    )


def update_squat(image, world, counter: RepCounter, runtime: dict) -> FrameDecision:
    if image is None or len(image) != 33:
        return _absent(counter)
    gate = AngleGate(**runtime["squat"])
    return _decision(
        exercise="스쿼트",
        image=image,
        world=world,
        counter=counter,
        gate=gate,
        chains=(
            (Joint.LEFT_HIP, Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
            (Joint.RIGHT_HIP, Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
        ),
        runtime=runtime,
        extra_note=None,
    )


EXERCISES = {
    "push_up": update_push_up,
    "squat": update_squat,
}
