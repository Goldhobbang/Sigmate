"""Directional exercise measurements on one completed repetition.

Coordinates are image pixels, with y increasing down. The optional feet follow
MediaPipe order: left/right heel, left/right foot index.
"""
import warnings

import numpy as np
from scipy.ndimage import median_filter

from sigmate_ai.coach.geometry import angle, fill_gaps, resample

SQUAT_RULES = ("depth", "knees_in", "torso_side", "knees_forward", "heels_up")
PUSH_RULES = ("depth", "extension", "hip_sag", "hip_pike", "elbows_out", "knees_bent")
RULES = {"squat": SQUAT_RULES, "push_up": PUSH_RULES}
REGIONS = {
    "depth": (11, 12, 13, 14), "knees_in": (13, 14), "torso_side": (5, 6, 11, 12),
    "knees_forward": (13, 14), "heels_up": (15, 16),
    "extension": (7, 8), "hip_sag": (11, 12), "hip_pike": (11, 12),
    "elbows_out": (7, 8), "knees_bent": (13, 14),
}
SQUAT_ERROR = dict(zip(SQUAT_RULES, (
    "ERR_SHALLOW_SQUAT", "ERR_KNEES_INSIDE", "ERR_TORSO_TO_SIDE", "ERR_KNEES_FORWARD", "ERR_LIFTED_HEELS",
)))
# side-only groups need visible sagittal motion. frontal groups need visible bilateral separation.
VISIBILITY = {"knees_in": "frontal", "torso_side": "frontal", "knees_forward": "sagittal", "elbows_out": "frontal"}


def _median(values, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _anchor(trace):
    """Use a short median around the movement extremum, excluding the end windows."""
    finite = np.flatnonzero(np.isfinite(trace))
    if len(finite) < 6:
        raise ValueError("movement anchor unavailable")
    smoothed = median_filter(np.interp(np.arange(len(trace)), finite, trace[finite]), size=5)
    index = 6 + int(np.argmax(smoothed[6:-6]))
    return slice(index-2, index+3)


def describe(pose, exercise, feet=None, *, phase_envelope=False):
    """Return per-rule measurements (larger is further in the error direction), and view cues."""
    pose = np.asarray(pose, dtype=float)
    if pose.ndim != 3 or pose.shape[1:] != (17, 2) or len(pose) < 6:
        raise ValueError("expected a shared-17 2D repetition")
    p = resample(fill_gaps(pose, max_gap=10))
    shoulder, elbow, wrist, hip, knee, ankle = [p[:, i:i+2] for i in (5, 7, 9, 11, 13, 15)]
    sm, wm, hm, km, am = [_median(v, axis=1) for v in (shoulder, wrist, hip, knee, ankle)]
    norm = lambda a: np.linalg.norm(a, axis=-1)
    torso = max(float(_median(norm(sm-hm))), 1e-6)
    legs = max(float(_median(norm(hip-knee)+norm(knee-ankle))), torso)
    arms = max(float(_median(norm(shoulder-elbow)+norm(elbow-wrist))), .40*torso)
    top_indices = np.r_[0:6, 42:48]
    knee_angle = _median(angle(hip, knee, ankle), axis=1)
    elbow_angle = _median(angle(shoulder, elbow, wrist), axis=1)
    hip_angle = _median(angle(shoulder, hip, knee), axis=1)
    elevation = (hm[:, 1]-am[:, 1])/legs if exercise == "squat" else (sm[:, 1]-wm[:, 1])/arms
    bottom = _anchor(elevation)
    at_top = lambda a: _median(np.asarray(a)[top_indices], axis=0)
    at_bottom = lambda a: _median(np.asarray(a)[bottom], axis=0)
    def persistent_high(a):
        if not phase_envelope:
            return at_bottom(a)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanpercentile(np.asarray(a)[6:42], 80, axis=0)

    widths = np.stack([norm(j[:, 0]-j[:, 1])/torso for j in (shoulder, hip, knee, ankle)])
    # Standing/top features are less affected by the error itself than measurements across the whole rep.
    view = np.r_[at_top(widths.T), _median(widths, axis=1),
                 at_top(np.abs(shoulder[:, 0, 1]-shoulder[:, 1, 1]))/torso]
    if exercise == "squat":
        stance = max(float(at_top(np.abs(ankle[:, 0, 0]-ankle[:, 1, 0]))), .15*torso)
        knee_width = np.abs(knee[:, 0, 0]-knee[:, 1, 0])/stance
        ankle_width = np.abs(ankle[:, 0, 0]-ankle[:, 1, 0])/stance
        closure = ankle_width-knee_width
        trunk_x = (sm[:, 0]-hm[:, 0])/torso
        roll = ((shoulder[:, 0, 1]-shoulder[:, 1, 1]) - (hip[:, 0, 1]-hip[:, 1, 1]))/torso
        shin_x = _median(np.abs(knee[:, :, 0]-ankle[:, :, 0])/np.maximum(norm(knee-ankle), 1e-6), axis=1)
        foot_rise = (at_top(ankle[:, :, 1])-ankle[:, :, 1])/legs
        base_foot_rise = max((x for x in persistent_high(foot_rise) if np.isfinite(x)), default=np.nan)
        measures = {
            "depth": [at_bottom(knee_angle)/180, (at_bottom(knee_angle)-at_top(knee_angle))/180,
                      at_top(elevation)-at_bottom(elevation), at_bottom((km[:, 1]-hm[:, 1])/legs)],
            "knees_in": [persistent_high(closure), persistent_high(closure)-at_top(closure)],
            "torso_side": ([persistent_high(abs(trunk_x-at_top(trunk_x))), persistent_high(abs(roll-at_top(roll)))]
                           if phase_envelope else [abs(at_bottom(trunk_x)-at_top(trunk_x)),
                                                   abs(at_bottom(roll)-at_top(roll))]),
            "knees_forward": [persistent_high(shin_x)],
            "heels_up": [base_foot_rise],
        }
        if feet is not None:
            feet = np.asarray(feet, dtype=float)
            if feet.shape != (len(pose), 4, 2):
                raise ValueError("foot landmarks must align with the repetition")
            aligned = resample(fill_gaps(feet, max_gap=6))
            heel, toe = aligned[:, :2], aligned[:, 2:]
            heel_rise = (toe[:, :, 1]-heel[:, :, 1])/legs
            # Heel extension relative to the stationary toe cancels small camera/body shifts.
            bottom_heel, top_heel = persistent_high(heel_rise), at_top(heel_rise)
            reliable = np.mean(np.isfinite(feet).all(axis=-1), axis=0)
            valid = np.minimum(reliable[:2], reliable[2:]) >= .65
            absolute = bottom_heel[valid & np.isfinite(bottom_heel)]
            change = (bottom_heel-top_heel)[valid & np.isfinite(bottom_heel-top_heel)]
            measures["heels_up"].extend([max(absolute, default=np.nan), max(change, default=np.nan)])
            forward = np.sign(at_bottom(toe[:, :, 0]-heel[:, :, 0]))
            beyond_toes = forward[None, :]*(knee[:, :, 0]-toe[:, :, 0])/legs
            sagittal_foot = at_bottom(np.abs(toe[:, :, 0]-heel[:, :, 0])) > .045*legs
            forward_est = persistent_high(beyond_toes)[valid & sagittal_foot]
            measures["knees_forward"].append(float(_median(forward_est)) if len(forward_est) else np.nan)
    else:
        line = am-sm
        along = np.sum((hm-sm)*line, axis=-1)/np.maximum(norm(line)**2, 1e-9)
        hip_offset = (hm[:, 1]-(sm+along[:, None]*line)[:, 1])/torso
        # Elbow travel beyond the shoulder/wrist support line, in image-space.
        shoulder_width = max(float(at_top(norm(shoulder[:, 0]-shoulder[:, 1]))), .20*torso)
        spread = (norm(elbow[:, 0]-elbow[:, 1])-norm(wrist[:, 0]-wrist[:, 1]))/shoulder_width
        measures = {
            "depth": [at_bottom(elbow_angle)/180, (at_bottom(elbow_angle)-at_top(elbow_angle))/180,
                      at_top(elevation)-at_bottom(elevation), -at_bottom(elevation)],
            "extension": [-at_top(elbow_angle)/180],
            "hip_sag": [persistent_high(hip_offset), at_top(hip_offset)],
            "hip_pike": [persistent_high(-hip_offset), -at_top(hip_offset)],
            "elbows_out": [persistent_high(spread)],
            "knees_bent": [persistent_high(-knee_angle)/180, persistent_high(-hip_angle)/180],
        }
    return {name: np.asarray(values, dtype=float) for name, values in measures.items()}, np.nan_to_num(view, nan=-1.)
