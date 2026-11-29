"""Normal-only squat scoring from published monocular MediaPipe world landmarks."""
import collections
import json
import shutil
import zipfile

import numpy as np

from . import biomechanics as geo, biomechanics_trial as trial, rehab26
from sigmate_ai.coach.geometry import MEDIAPIPE, angle, fill_gaps, resample
from sigmate_ai.coach.reference import save_json

WORLD = trial.WORK / "world"


def materialize_world(archive):
    WORLD.mkdir(parents=True, exist_ok=True)
    raw_path = trial.WORK / "world-source.npy"
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if m.filename.startswith("mediapipe/ex6/")
                   and m.filename.endswith("_3d.npy")]
        if len(members) != 15:
            raise ValueError("Missing official Ex6 world recordings")
        try:
            for member in members:
                path = WORLD / (member.filename.rsplit("/", 1)[1][:-4] + ".npz")
                if path.exists():
                    continue
                with z.open(member) as source, raw_path.open("wb") as dest:
                    shutil.copyfileobj(source, dest, 1024*1024)
                data = np.load(raw_path, mmap_mode="r", allow_pickle=False)
                if data.shape[1:] != (33, 4):
                    raise ValueError("Unexpected 3D pose layout")
                selected = data[:, MEDIAPIPE + [29, 30, 31, 32]]
                positions = np.asarray(selected[:, :, :3], dtype=np.float32)
                positions[selected[:, :, 3] < .45] = np.nan
                pending = path.with_suffix(".tmp.npz")
                np.savez_compressed(pending, poses=positions)
                pending.replace(path)
                del data, selected, positions
        finally:
            raw_path.unlink(missing_ok=True)


def world_measures(raw):
    q = resample(fill_gaps(raw, max_gap=10))
    shoulder, hip, knee, ankle, heel, toe = [q[:, i:i+2] for i in [5, 11, 13, 15, 17, 19]]
    median = geo._median
    sm, hm, km, am = [median(pair, axis=1) for pair in (shoulder, hip, knee, ankle)]
    leg_scale = float(median(np.linalg.norm(hip-knee, axis=-1)+np.linalg.norm(knee-ankle, axis=-1)))
    torso_scale = float(median(np.linalg.norm(sm-hm, axis=-1)))
    if not np.isfinite(leg_scale+torso_scale) or min(leg_scale, torso_scale) < 1e-6:
        return {r: np.full(len(trial.FLOORS["squat"][r]), np.nan) for r in geo.SQUAT_RULES}

    elev = (hm[:, 1]-am[:, 1])/leg_scale
    top = np.r_[0:6, 42:48]
    if np.isfinite(elev).sum() < 6:
        return {r: np.full(len(trial.FLOORS["squat"][r]), np.nan) for r in geo.SQUAT_RULES}
    bottom = geo._anchor(elev)
    at_top = lambda x: median(np.asarray(x)[top], axis=0)
    at_bottom = lambda x: median(np.asarray(x)[bottom], axis=0)
    horizontal = lambda x: x[..., (0, 2)]
    # The hip/shoulder axis at top is horizontal and identifies anatomical left/right.
    lateral = at_top(horizontal(shoulder[:, 1]-shoulder[:, 0] + hip[:, 1]-hip[:, 0]))
    lateral = lateral / max(np.linalg.norm(lateral), 1e-8)
    forward = np.array([lateral[1], -lateral[0]])
    foot_direction = np.dot(horizontal(median(toe-heel, axis=1)), forward)
    forward = forward*np.sign(at_top(foot_direction))
    if not np.isfinite(forward).all() or np.linalg.norm(forward) < .1:
        forward = np.full(2, np.nan)
    # The two widths share a stance-relative transverse axis, including from side cameras.
    stance = max(abs(at_top(horizontal(ankle[:, 1]-ankle[:, 0]) @ lateral)), .12*leg_scale)
    narrow = (np.abs(horizontal(ankle[:, 1]-ankle[:, 0]) @ lateral) -
              np.abs(horizontal(knee[:, 1]-knee[:, 0]) @ lateral))/stance
    flex = median(angle(hip, knee, ankle), axis=1)/180
    lateral_lean = horizontal(sm-hm) @ lateral/torso_scale
    roll = ((shoulder[:, 0, 1]-shoulder[:, 1, 1]) - (hip[:, 0, 1]-hip[:, 1, 1]))/torso_scale
    shin_forward = median(horizontal(knee-ankle) @ forward, axis=1)/leg_scale
    knee_forward = median(horizontal(knee-toe) @ forward, axis=1)/leg_scale
    lift = (toe[..., 1]-heel[..., 1])/leg_scale
    lift_b, lift_t = at_bottom(lift), at_top(lift)
    heel_valid = np.minimum(np.mean(np.isfinite(raw[:, 17:19]).all(axis=-1), axis=0),
                            np.mean(np.isfinite(raw[:, 19:21]).all(axis=-1), axis=0)) >= .65
    rise = lambda x: max(x[heel_valid & np.isfinite(x)], default=np.nan)
    ankle_drop = (at_top(ankle[..., 1]-toe[..., 1])-(ankle[..., 1]-toe[..., 1]))/leg_scale
    return {
        "depth": np.array([at_bottom(flex), at_bottom(flex)-at_top(flex), at_top(elev)-at_bottom(elev),
                           at_bottom((km[:, 1]-hm[:, 1])/leg_scale)]),
        "knees_in": np.array([at_bottom(narrow), at_bottom(narrow)-at_top(narrow)]),
        "torso_side": np.array([abs(at_bottom(lateral_lean)-at_top(lateral_lean)),
                               abs(at_bottom(roll)-at_top(roll))]),
        "knees_forward": np.array([at_bottom(shin_forward), at_bottom(knee_forward)]),
        "heels_up": np.array([rise(at_bottom(ankle_drop)), rise(lift_b), rise(lift_b-lift_t)]),
    }


def run():
    if len(list(WORLD.glob("*_3d.npz"))) != 15:
        materialize_world(trial.WORK / "official-pose.zip")
    rows = trial.prepare_rows("squat", with_feet=True)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["subject"], row["camera"]].append(row)
    people = json.loads((rehab26.DATA / "subject-map.json").read_text())
    world_by_id = {}
    for person, alias in people.items():
        for camera in (1, 2, 3):
            with np.load(WORLD / f"ex6_{person}_cam{camera}_3d.npz", allow_pickle=False) as z:
                clip = z["poses"]
            for row in groups[alias, camera]:
                a = row["start"]
                world = clip[a:a+len(row["pose"])].copy()
                assert len(world) == len(row["pose"])
                world[~np.isfinite(row["pose"][:, [5, 6, 11, 12]]).all((1, 2))] = np.nan
                world_by_id[row["id"]] = world_measures(world)

    setup = trial.read_setup(rows)
    views = np.asarray([r["view"] for r in rows])
    mono = trial.measure_matrix(rows, "squat", True)
    world_x = {r: np.stack([world_by_id[row["id"]][r] for row in rows]) for r in geo.SQUAT_RULES}
    variants = {"world": [], "two_d_world_mean": []}
    audit = []
    for fold, split in enumerate(trial.splits(rows, "squat"), 1):
        a, b, c = [np.array(sorted(i for i in ix if k == 2 or not rows[i]["bad"]))
                   for k, ix in enumerate(split)]
        evaluation = np.r_[b, c]
        timed = []
        for x, visible in [(mono, True), (world_x, False)]:
            predict, _ = trial.score_all({r: q[evaluation] for r, q in x.items()}, setup[evaluation],
                                         {r: q[a] for r, q in x.items()}, setup[a], views[a], "squat",
                                         use_view_visibility=visible)
            timed.append(predict["two_rule_mean"])
        (mono_scores, mono_rank), (world_scores, world_rank) = [(np.array([r[0] for r in values]),
                                                                 [r[1] for r in values]) for values in timed]
        q_mono = trial.percentile(mono_scores[:len(b)], .95)
        q_world = trial.percentile(world_scores[:len(b)], .95)
        combined = (mono_scores/q_mono+world_scores/q_world)/2
        q_mix = trial.percentile(combined[:len(b)], .95)
        for name, vector, ranks in [("world", world_scores/q_world, world_rank),
                                    ("two_d_world_mean", combined/q_mix, world_rank)]:
            variants[name].extend((rows[i], s, rank) for i, s, rank in
                                  zip(c, vector[len(b):], ranks[len(b):]))
        audit.append(dict(fold=fold, q95_mono=q_mono, q95_world=q_world, q95_mix=q_mix))
        print("WORLD FOLD", fold, flush=True)
    output = {"folds": audit, "methods": {k: trial.summarize(v, "squat") for k, v in variants.items()}}
    save_json(trial.OUT / "world.json", output)
    print({k: v["overall"] for k, v in output["methods"].items()}, flush=True)


if __name__ == "__main__":
    run()
