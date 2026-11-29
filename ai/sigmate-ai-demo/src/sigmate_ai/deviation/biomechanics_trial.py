"""Compare five normal-only biomechanics scoring ablations on fixed subject splits."""
from __future__ import annotations

import argparse
import collections
import json
import math
import shutil
import zipfile

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, roc_curve

from . import biomechanics as geo, pushup_trial, rehab26
from .phase_trial import VIEWS, metrics
from sigmate_ai.coach.reference import save_json

OUT = rehab26.DOCS / "biomechanics"
WORK = rehab26.ROOT / "runs/biomechanics-v4"
FEET = WORK / "feet"
METHODS = ("pooled", "by_view", "with_feet", "near_setup", "two_rule_mean")
FLOORS = {
    "squat": {"depth": [.045, .05, .035, .035], "knees_in": [.09, .08], "torso_side": [.035, .04],
              "knees_forward": [.045, .045], "heels_up": [.016, .02, .02]},
    "push_up": {"depth": [.045, .05, .04, .04], "extension": [.045], "hip_sag": [.045, .045],
                "hip_pike": [.045, .045], "elbows_out": [.12], "knees_bent": [.055, .055]},
}


def materialize_feet(archive):
    """Keep only the four needed 2D landmarks; extract one member at a time."""
    FEET.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if m.filename.startswith("mediapipe/ex6/")
                   and m.filename.endswith("_2d.npy")]
        if len(members) != 15:
            raise ValueError("Missing official Ex6 MediaPipe recordings")
        raw_path = WORK / "foot-source.npy"
        try:
            for member in members:
                dest = FEET / (member.filename.rsplit("/", 1)[1][:-4]+".npz")
                if dest.exists():
                    continue
                with z.open(member) as source, raw_path.open("wb") as dest_file:
                    shutil.copyfileobj(source, dest_file, 1024*1024)
                raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
                if raw.shape[1:] != (33, 4):
                    raise ValueError("Unexpected MediaPipe positions")
                poses = np.asarray(raw[:, 29:33, :2], dtype=np.float32)
                confidence = raw[:, 29:33, 3]
                poses[confidence < .45] = np.nan
                pending = dest.with_suffix(".tmp.npz")
                np.savez_compressed(pending, poses=poses)
                pending.replace(dest)
                del raw, confidence, poses
        finally:
            raw_path.unlink(missing_ok=True)


def prepare_rows(exercise, with_feet, *, phase_envelope=False):
    if exercise == "push_up":
        rows = pushup_trial.load()
        for row in rows:
            row["measures"], row["setup"] = geo.describe(row["pose"], exercise, phase_envelope=phase_envelope)
        return rows
    rows = rehab26.read_rows()[0]
    if with_feet:
        people = json.loads((rehab26.DATA / "subject-map.json").read_text())
        groups = collections.defaultdict(list)
        for row in rows:
            groups[row["subject"], row["camera"]].append(row)
        for person, alias in people.items():
            for camera in (1, 2, 3):
                with np.load(FEET / f"ex6_{person}_cam{camera}_2d.npz", allow_pickle=False) as data:
                    clip = data["poses"]
                for row in groups[alias, camera]:
                    start = row["start"]
                    foot = clip[start:start+len(row["pose"])].copy()
                    if foot.shape != (len(row["pose"]), 4, 2):
                        raise ValueError("Foot and body estimates do not share the frame axis")
                    low_quality = ~np.isfinite(row["pose"][:, [5, 6, 11, 12]]).all((1, 2))
                    foot[low_quality] = np.nan
                    row["measures"], row["setup"] = geo.describe(row["pose"], exercise, foot, phase_envelope=phase_envelope)
    else:
        for row in rows:
            row["measures"], row["setup"] = geo.describe(row["pose"], exercise, phase_envelope=phase_envelope)
    return rows


def measure_matrix(rows, exercise, feet):
    arrays = {}
    for rule in geo.RULES[exercise]:
        if rule == "heels_up":
            length = 3 if feet else 1
        elif rule == "knees_forward":
            length = 2 if feet else 1
        else:
            length = len(FLOORS[exercise][rule])
        arrays[rule] = np.stack([r["measures"][rule][:length] for r in rows])
    return arrays


def estimate(bank, floors, *, upper_tail=False):
    center = np.zeros(bank.shape[1])
    spread = np.array(floors)
    for k, floor in enumerate(floors):
        observed = bank[:, k][np.isfinite(bank[:, k])]
        if len(observed) < 8:
            center[k] = np.nan
            continue
        center[k] = np.median(observed)
        dispersion = ((np.percentile(observed, 90)-center[k])/1.282 if upper_tail
                      else 1.4826*np.median(abs(observed-center[k])))
        spread[k] = max(dispersion, floor)
    return center, spread


def fitted_groups(x, exercise, train, views, *, upper_tail=False):
    groups = {}
    for view in ("all", *VIEWS):
        indices = train if view == "all" else train[views[train] == view]
        if len(indices) >= 12:
            groups[view] = {r: estimate(vals[indices], FLOORS[exercise][r][:vals.shape[1]], upper_tail=upper_tail)
                            for r, vals in x.items()}
    return groups


def rule_score(value, fit, visibility):
    direction = (value-fit[0])/fit[1]
    direction = np.maximum(direction[np.isfinite(direction)], 0)
    if not len(direction):
        return 0.
    # A second independent measurement reduces the effect of one unstable joint.
    evidence = np.sort(direction)
    return float(visibility * (.65*evidence[-1]+.35*evidence[-min(2, len(evidence))]))


def gate(rule, view_prob, labels):
    hides = {"frontal": "side", "sagittal": "front"}.get(geo.VISIBILITY.get(rule))
    if hides is None or hides not in labels:
        return 1.
    p = float(view_prob[labels.index(hides)])
    return 0. if p >= .80 else 1.-p


def read_setup(rows):
    return np.stack([r["setup"] for r in rows])


def fit_predict(train_x, train_setup, train_views, exercise, good_setup, upper_tail):
    router = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=5, class_weight="balanced",
                                  random_state=2609, n_jobs=1).fit(train_setup, train_views)
    prob = router.predict_proba(good_setup)
    labels = router.classes_.tolist()
    full = fitted_groups(train_x, exercise, np.arange(len(train_views)), train_views, upper_tail=upper_tail)
    reduced = dict(train_x)
    if exercise == "squat":
        reduced = {rule: arr[:, :1] if rule in ("heels_up", "knees_forward") else arr
                   for rule, arr in train_x.items()}
    common = fitted_groups(reduced, exercise, np.arange(len(train_views)), train_views, upper_tail=upper_tail)
    setup_center = np.median(train_setup, axis=0)
    setup_scale = np.maximum(np.median(abs(train_setup-setup_center), axis=0)*1.4826, .06)
    return prob, labels, full, common, setup_scale


def score_all(test_x, test_setup, train_x, train_setup, train_views, exercise, *, use_view_visibility=True, upper_tail=False):
    probabilities, labels, full, common, setup_scale = fit_predict(
        train_x, train_setup, train_views, exercise, test_setup, upper_tail)
    predicted_views = np.asarray(labels)[np.argmax(probabilities, axis=1)]
    ranked = {method: [] for method in METHODS}
    for i, (prob, view) in enumerate(zip(probabilities, predicted_views)):
        visibility = {r: gate(r, prob, labels) if use_view_visibility else 1.
                      for r in geo.RULES[exercise]}
        full_view = full.get(view, full["all"])
        reduced_view = common.get(view, common["all"])
        distances = np.mean(((train_setup-test_setup[i])/setup_scale)**2, axis=1)
        candidates = np.flatnonzero(train_views == view)
        if len(candidates) < 24:
            candidates = np.arange(len(train_views))
        near = candidates[np.argsort(distances[candidates])[:36]]
        local = {}
        for rule, bank in train_x.items():
            center, scale = estimate(bank[near], FLOORS[exercise][rule][:bank.shape[1]], upper_tail=upper_tail)
            prior_center, prior_scale = full_view[rule]
            center = np.where(np.isfinite(center), .65*center+.35*prior_center, prior_center)
            scale = np.maximum(.65*scale+.35*prior_scale, .7*prior_scale)
            local[rule] = (center, scale)
        for method, fit in (("pooled", common["all"]), ("by_view", reduced_view), ("with_feet", full_view),
                            ("near_setup", local), ("two_rule_mean", local)):
            ranking = []
            for rule, est in fit.items():
                value = test_x[rule][i, :len(est[0])]
                ranking.append((rule_score(value, est, visibility[rule]), rule))
            ranking.sort(reverse=True)
            score = ranking[0][0] if method != "two_rule_mean" else (ranking[0][0]+ranking[1][0])*.5
            ranked[method].append((score, [r for _, r in ranking]))
    return ranked, predicted_views


def percentile(raw, q):
    clean = np.sort(np.asarray(raw)[np.isfinite(raw)])
    if not len(clean):
        raise ValueError("No normal calibration scores")
    return max(.01, float(clean[min(len(clean)-1, math.ceil((len(clean)+1)*q)-1)]))


def splits(rows, exercise):
    if exercise == "push_up":
        yield [{i for i, r in enumerate(rows) if r["split"] == role}
               for role in ("train", "validation", "test")]
    else:
        people = sorted({r["subject"] for r in rows})
        for fold in range(len(people)):
            yield [{i for i, r in enumerate(rows) if r["subject"] in subjects}
                   for subjects in rehab26.fold_roles(people, fold)]


def score_metrics(values):
    labels = np.array([r["bad"] for r, *_ in values], dtype=bool)
    scores = np.array([s for _, s, *_ in values])
    result = metrics(labels, scores, scores > 1.)
    if len(set(labels)) == 2:
        fpr, tpr, _ = roc_curve(labels, scores)
        result["heldout_tpr_at_max_10pct_fpr"] = float(max(tpr[fpr <= .10]))
        result["partial_auroc_fpr_le_10pct"] = float(roc_auc_score(labels, scores, max_fpr=.10))
    return result


def summarize(values, exercise):
    report = {"overall": score_metrics(values),
              "by_view": {v: score_metrics([x for x in values if x[0]["view"] == v]) for v in VIEWS},
              "by_person": {str(p): score_metrics([x for x in values if x[0]["subject"] == p])
                            for p in sorted({r["subject"] for r, *_ in values})}}
    person_auc = [v["auroc"] for v in report["by_person"].values() if v["auroc"] is not None]
    report["mean_participant_auroc"] = float(np.mean(person_auc))
    if exercise == "push_up":
        clips = collections.defaultdict(list)
        for row, value, rank in values:
            if "id" in row:
                clips[row["id"].rsplit("_rep", 1)[0]].append((row, value, rank))
        if clips:
            assert all(len({row["bad"] for row, _, _ in clip}) == 1 for clip in clips.values())
            report["clip_mean"] = score_metrics([
                (clip[0][0], np.mean([value for _, value, _ in clip]), None) for clip in clips.values()])
    if exercise == "squat":
        report["by_error"] = {}
        good = [x for x in values if not x[0]["bad"]]
        for rule, code in geo.SQUAT_ERROR.items():
            bad = [x for x in values if x[0].get("intended_error") == code]
            if bad:
                report["by_error"][code] = score_metrics(good+bad)
                report["by_error"][code]["exact_rule_top1"] = np.mean([rank[0] == rule for _, _, rank in bad])
        known = [(r, rank) for r, _, rank in values if r.get("intended_error") in rehab26.REGIONS]
        if known:
            report["error_type_hit"] = {
                "top"+str(k): float(np.mean([r["intended_error"] in [geo.SQUAT_ERROR[rule] for rule in rank[:k]]
                                              for r, rank in known]))
                for k in (1, 2)}
            report["localization"] = {
                "top"+str(k): float(np.mean([bool(set().union(*(geo.REGIONS[x] for x in rs[:k]))
                                                  & rehab26.REGIONS[r["intended_error"]]) for r, rs in known]))
                for k in (1, 2)}
        physical = collections.defaultdict(list)
        for row, value, rank in values:
            if "physical_rep" in row:
                physical[row["physical_rep"]].append((row, value, rank))
        if physical:
            report["physical_rep_view_averaged"] = score_metrics([
                (group[0][0], np.mean([s for _, s, _ in group]), []) for group in physical.values()])
    return report


def evaluate(rows, exercise, with_feet, external):
    setup = read_setup(rows)
    known_views = np.asarray([r["view"] for r in rows])
    x = measure_matrix(rows, exercise, with_feet)
    results = {method: [] for method in METHODS}
    transferred = {}
    audits = []
    for n, (tr, ca, te) in enumerate(splits(rows, exercise), 1):
        tr, ca, te = [np.array(sorted(i for i in ids if leg == 2 or not rows[i]["bad"]))
                      for leg, ids in enumerate((tr, ca, te))]
        people = [{rows[i]["subject"] for i in v} for v in (tr, ca, te)]
        if any(a & b for i, a in enumerate(people) for b in people[i+1:]):
            raise ValueError("Participant leakage")
        source = {rule: arr[tr] for rule, arr in x.items()}
        if not len(tr) or not len(ca) or not len(te):
            raise ValueError("Empty participant partition")
        indices = np.r_[ca, te]
        candidates, views = score_all({r: arr[indices] for r, arr in x.items()}, setup[indices],
                                       source, setup[tr], known_views[tr], exercise)
        record = dict(fold=n, good_fit=len(tr), good_calibration=len(ca), test=len(te),
                      view_accuracy=float(np.mean(views[len(ca):] == known_views[te])), thresholds={})
        for method, pairs in candidates.items():
            q95, q99 = [percentile([v for v, _ in pairs[:len(ca)]], q) for q in (.95, .99)]
            record["thresholds"][method] = {"q95": q95, "q99": q99}
            results[method].extend((rows[i], s/q95, rank) for i, (s, rank) in zip(te, pairs[len(ca):]))
        audits.append(record)
        print("FOLD", exercise, n, "view_accuracy", round(record["view_accuracy"], 3), flush=True)
        if n == 1 and external:
            for cohort, other in external.items():
                alt, _ = score_all(measure_matrix(other, exercise, with_feet), read_setup(other),
                                   source, setup[tr], known_views[tr], exercise)
                transferred[cohort] = {
                    method: score_metrics([(row, s/record["thresholds"][method]["q95"], rank)
                                           for row, (s, rank) in zip(other, pairs)])
                    for method, pairs in alt.items()}
    return {"folds": audits, "methods": {k: summarize(v, exercise) for k, v in results.items()},
            "external_fold_one": transferred}


def load_transfer_squats(with_feet):
    from .train import collect

    old, _ = collect()
    cohorts = collections.defaultdict(list)
    for row in old:
        if row["profile"] != "squat" or row["split"] != "test":
            continue
        value, row["setup"] = geo.describe(row["pose"], "squat")
        if with_feet:
            # Shared-17 caches from earlier studies cannot supply toes or heels.
            value["heels_up"] = np.r_[value["heels_up"], np.nan, np.nan]
            value["knees_forward"] = np.r_[value["knees_forward"], np.nan]
        row["measures"] = value
        cohorts[row["dataset"]].append(row)
    return cohorts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", choices=geo.RULES, required=True)
    parser.add_argument("--official-feet", action="store_true")
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    with_feet = args.exercise == "squat" and args.official_feet
    archive = WORK / "official-pose.zip"
    if with_feet and len(list(FEET.glob("*_2d.npz"))) != 15:
        materialize_feet(archive)
    rows = prepare_rows(args.exercise, with_feet)
    external = load_transfer_squats(with_feet) if args.external and args.exercise == "squat" else {}
    result = evaluate(rows, args.exercise, with_feet, external)
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / (args.exercise + ".json"), result)
    print(args.exercise, json.dumps({k: v["overall"] for k, v in result["methods"].items()}), flush=True)


if __name__ == "__main__":
    main()
