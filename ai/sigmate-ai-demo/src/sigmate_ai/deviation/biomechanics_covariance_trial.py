"""Anatomical feature conditioning with a normal-only covariance estimate."""
import argparse
import collections

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier

from . import biomechanics as geo, biomechanics_trial as trial
from .biomechanics_calibration import normalize
from sigmate_ai.coach.reference import save_json


def standardize(matrix, minimum_scale):
    center, scale = trial.estimate(matrix, minimum_scale)
    return np.nan_to_num(center), scale


def fit_view(x, cols, inds, floors):
    center, scale = standardize(x[inds], floors)
    standard = (x[inds]-center)/scale
    # The covariance fit should not chase rare pose-tracking spikes among the good data.
    model = LedoitWolf().fit(np.clip(np.nan_to_num(standard), -4, 4))
    precision = model.precision_
    return center, scale, model.location_, precision, cols


def score(vector, parameters, exercise, prob, classes, conditional):
    center, scale, location, precision, columns = parameters
    z = (vector-center)/scale
    finite = np.isfinite(z)
    centered = np.where(finite, z-location, 0.)
    innov = (precision@centered)/np.sqrt(np.maximum(np.diag(precision), 1e-6))
    signal = np.where(finite, (.4*z+.6*innov) if conditional else z, np.nan)
    rules = {}
    for rule, slc in columns.items():
        sub = signal[slc]
        sub_finite = np.sort(np.maximum(sub[np.isfinite(sub)], 0.))
        magnitude = (.65*sub_finite[-1]+.35*sub_finite[-min(2, len(sub_finite))]) if len(sub_finite) else 0.
        rules[rule] = magnitude*trial.gate(rule, prob, classes)
    rank = sorted(rules, key=rules.get, reverse=True)
    main_score = (rules[rank[0]]+rules[rank[1]])*.5 if exercise == "squat" else rules[rank[0]]
    return main_score, rank


def external_squat_rows():
    from .train import Safe, collect
    from .rehab26 import ROOT

    rows, _ = collect()
    cohorts = collections.defaultdict(list)
    for row in rows:
        if row["profile"] == "squat" and row["split"] == "test":
            cohorts[row["dataset"]].append(row)
    with (ROOT / "data/ec3d/data_3D.pickle").open("rb") as f:
        original = Safe(f).load()
    groups = collections.defaultdict(list)
    regions = {2: {15, 16}, 3: {13, 14}, 4: {11, 12, 13, 14}, 5: {5, 6, 11, 12}}
    mapping = [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]
    for index, label in enumerate(original["labels"]):
        if label[0] == "SQUAT" and int(label[2]) in regions:
            groups[tuple(label[:4])].append(index)
    for labels, ids in groups.items():
        order = np.argsort(original["labels"][ids, 4].astype(int))
        xyz = original["poses"][np.asarray(ids)[order]].transpose(0, 2, 1)[:, mapping]
        up = np.nanmedian(xyz[:, 0]-(xyz[:, 15]+xyz[:, 16])/2, axis=0)
        vertical = int(np.argmax(abs(up)))
        horizontal = 0 if vertical != 0 else 1
        xy = np.stack([xyz[:, :, horizontal], -np.sign(up[vertical])*xyz[:, :, vertical]], axis=-1)
        cohorts["ec3d"].append(dict(pose=xy, region=regions[int(labels[2])]))
    return cohorts


def infer(poses, setup, router, fitted, exercise, conditional):
    probabilities = router.predict_proba(setup)
    labels = router.classes_.tolist()
    inferred = np.array(labels)[np.argmax(probabilities, axis=1)]
    predictions = [score(vector, fitted.get(view, fitted["all"]), exercise, weights, labels, conditional)
                   for vector, view, weights in zip(poses, inferred, probabilities)]
    return np.array([value for value, _ in predictions]), [rank for _, rank in predictions], inferred


def external_report(cohorts, exercise, router, fitted, cal_values, cal_view, cal_people):
    output = {}
    for name, rows in cohorts.items():
        descriptors, accepted = [], []
        for row in rows:
            try:
                measures, geometry = geo.describe(row["pose"], exercise)
            except ValueError:
                continue
            # Older sources have no heel/foot-index points in the shared pose cache.
            array = [np.pad(measures[r], (0, len(trial.FLOORS[exercise][r])-len(measures[r])),
                            constant_values=np.nan) for r in geo.RULES[exercise]]
            descriptors.append((np.concatenate(array), geometry))
            accepted.append(row)
        pose, setup = map(np.stack, zip(*descriptors))
        values, ranks, views = infer(pose, setup, router, fitted, exercise, True)
        values = normalize(values, cal_values, views, cal_view, cal_people, "view")
        if name == "ec3d":
            # Region overlap follows the prior EC3D proxy. Each rule can name several joints.
            output[name] = {
                "n": len(accepted), "excluded": len(rows)-len(accepted),
                "top_rule_region_overlap": {
                    f"top{k}": float(np.mean([any(set(geo.REGIONS[r]) & row["region"] for r in rank[:k])
                                              for rank, row in zip(ranks, accepted)]))
                    for k in (1, 2)},
            }
        else:
            output[name] = trial.score_metrics(list(zip(accepted, values, ranks)))
            output[name]["excluded"] = len(rows)-len(accepted)
    return output


def run(exercise, *, external=False):
    feet = exercise == "squat"
    rows = trial.prepare_rows(exercise, with_feet=feet)
    mats = trial.measure_matrix(rows, exercise, feet)
    setup = trial.read_setup(rows)
    view = np.array([r["view"] for r in rows])
    people = np.array([r["subject"] for r in rows])
    values = np.hstack(list(mats.values()))
    columns = {}
    floors = []
    start = 0
    for rule, val in mats.items():
        width = val.shape[1]
        columns[rule] = slice(start, start+width)
        start += width
        floors.extend(trial.FLOORS[exercise][rule][:width])

    output = {k: [] for k in ("uncorrelated", "conditional", "conditional_view_q95")}
    transfer = {}
    for fold, groups in enumerate(trial.splits(rows, exercise), 1):
        a, b, c = [np.array(sorted(i for i in ids if j == 2 or not rows[i]["bad"]))
                   for j, ids in enumerate(groups)]
        router = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=5, class_weight="balanced",
                                      random_state=2609, n_jobs=1).fit(setup[a], view[a])
        fitted = {"all": fit_view(values, columns, a, floors)}
        for angle in trial.VIEWS:
            inds = a[view[a] == angle]
            if len(inds) >= 24:
                fitted[angle] = fit_view(values, columns, inds, floors)
        for conditional in (False, True):
            indices = np.r_[b, c]
            numbers, ranks, inferred = infer(values[indices], setup[indices], router, fitted, exercise, conditional)
            ranks = ranks[len(b):]
            if fold == 1 and conditional and external and feet:
                transfer = external_report(external_squat_rows(), exercise, router, fitted,
                                           numbers[:len(b)], inferred[:len(b)], people[b])
            modes = [("conditional", "global"), ("conditional_view_q95", "view")] if conditional else [("uncorrelated", "global")]
            for key, mode in modes:
                norm = normalize(numbers[len(b):], numbers[:len(b)], inferred[len(b):], inferred[:len(b)],
                                 people[b], mode)
                output[key].extend((rows[i], s, rank) for i, s, rank in zip(c, norm, ranks))
        print("COVARIANCE FOLD", exercise, fold, flush=True)
    metrics = {"methods": {key: trial.summarize(scored, exercise) for key, scored in output.items()},
               "external_fold_one_conditional_view": transfer}
    save_json(trial.OUT / (exercise+"-covariance.json"), metrics)
    print(exercise, {k: v["overall"] for k, v in metrics["methods"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", choices=geo.RULES, required=True)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    run(args.exercise, external=args.external)
