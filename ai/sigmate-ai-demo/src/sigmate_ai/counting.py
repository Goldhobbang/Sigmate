"""Phase state machine with confirmation frames.

An unstable frame does not increment the repetition count. A repetition is
recorded only after a confirmed flexed phase is followed by a confirmed
extended phase. Thresholds live in the caller and are not learned.
"""

from dataclasses import dataclass
from enum import Enum


class Phase(str, Enum):
    UNKNOWN = "unknown"
    EXTENDED = "extended"
    FLEXED = "flexed"


@dataclass(frozen=True)
class AngleGate:
    flexed_below: float
    extended_above: float


def observe_phase(angle: float | None, gate: AngleGate, previous: Phase) -> Phase | None:
    if angle is None:
        return None
    if angle != angle:
        return None
    if angle <= gate.flexed_below:
        return Phase.FLEXED
    if angle >= gate.extended_above:
        return Phase.EXTENDED
    if previous is Phase.UNKNOWN:
        return Phase.UNKNOWN
    return previous


@dataclass
class RepCounter:
    confirm_frames: int = 4
    phase: Phase = Phase.UNKNOWN
    repetitions: int = 0
    _pending: Phase | None = None
    _pending_count: int = 0
    _saw_flexed: bool = False

    def reset(self) -> None:
        self.phase = Phase.UNKNOWN
        self.repetitions = 0
        self._pending = None
        self._pending_count = 0
        self._saw_flexed = False

    def update(self, *, stable: bool, observed: Phase | None) -> str:
        if not stable or observed is None:
            self._pending = None
            self._pending_count = 0
            return "withheld"
        if observed is Phase.UNKNOWN:
            self._pending = None
            self._pending_count = 0
            return "pending"
        if observed == self._pending:
            self._pending_count += 1
        else:
            self._pending = observed
            self._pending_count = 1
        if self._pending_count < self.confirm_frames:
            return "pending"
        if self.phase != observed:
            if self.phase is Phase.FLEXED and observed is Phase.EXTENDED and self._saw_flexed:
                self.repetitions += 1
                self._saw_flexed = False
            if observed is Phase.FLEXED:
                self._saw_flexed = True
            self.phase = observed
        return "accepted"
