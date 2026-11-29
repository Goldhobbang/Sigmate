import numpy as np

from sigmate_ai.deviation.biomechanics import describe
from sigmate_ai.deviation.synthetic import sequence


def test_shallower_squat_increases_depth_residual_measurement():
    pose = sequence("squat")
    shallow = pose.copy()
    shallow[:, 5:13, 1] = pose[0, 5:13, 1] + .4 * (pose[:, 5:13, 1] - pose[0, 5:13, 1])
    normal, _ = describe(pose, "squat")
    partial, _ = describe(shallow, "squat")
    assert partial["depth"][2] > normal["depth"][2]


def test_pushup_hip_sag_and_scale():
    pose = sequence("push_up")
    low_hips = pose.copy()
    low_hips[14:32, 11:13, 1] += .13
    original, _ = describe(pose, "push_up")
    shifted, _ = describe(low_hips, "push_up")
    transformed, _ = describe(low_hips * 200 + [75, 110], "push_up")
    assert shifted["hip_sag"][0] > original["hip_sag"][0]
    for rule in shifted:
        np.testing.assert_allclose(shifted[rule], transformed[rule], atol=1e-7)


def test_heel_lift_has_positive_direction():
    pose = sequence("squat")
    feet = np.concatenate([pose[:, 15:17] + [0, .02], pose[:, 15:17] + [-.05, .04]], axis=1)
    off_floor = feet.copy()
    off_floor[12:38, :2, 1] -= .10
    flat, _ = describe(pose, "squat", feet)
    raised, _ = describe(pose, "squat", off_floor)
    assert raised["heels_up"][2] > flat["heels_up"][2]


def test_smaller_chest_excursion_increases_pushup_depth_measurement():
    pose = sequence("push_up")
    partial = pose.copy()
    partial[:, 5:7, 1] = pose[0, 5:7, 1] + .4 * (pose[:, 5:7, 1] - pose[0, 5:7, 1])
    normal, _ = describe(pose, "push_up")
    shallow, _ = describe(partial, "push_up")
    assert shallow["depth"][2] > normal["depth"][2]
