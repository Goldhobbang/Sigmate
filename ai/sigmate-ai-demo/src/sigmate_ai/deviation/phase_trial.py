"""Good-only ablations on fixed participant splits. Run on the designated training server."""
import json
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from . import pushup_trial, rehab26
from .model import ANGLE_JOINTS, phases
from sigmate_ai.coach.reference import save_json

OUT = rehab26.DOCS / "followup"
VIEWS = ("front", "diagonal", "side")
FLOORS = np.array([8] * 6 + [7, 8, .12, .18, .10])
METHODS = ("global_phase", "routed_phase", "nearby_normal")
COLUMNS = {"squat": [0, 1, 4, 5, 6, 8], "push_up": [2, 3, 4, 5, 7, 9, 10]}


def describe(row, exercise):
    pose, features = row["prepared"]
    period = phases(features, exercise)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        descriptor = np.array([np.nanmedian(features[period == k], axis=0) for k in range(4)])
        widths = [np.linalg.norm(pose[:, a] - pose[:, b], axis=1)
                  for a, b in [(5, 6), (11, 12), (13, 14), (15, 16)]]
        view_features = np.nanpercentile(widths, [20, 50, 80], axis=1).ravel()
    return descriptor[:, COLUMNS[exercise]], np.nan_to_num(view_features, nan=-1)


def fit_group(x, floors):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nanmedian(x, axis=0)
        scale = np.maximum(1.4826 * np.nanmedian(abs(x - center), axis=0), floors)
    return center, scale, x


def cells(sample, group, near):
    center, scale, bank = group
    if near:
        # Match whole repetitions, then estimate the expected trajectory from five exemplars.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            delta = np.abs((bank - sample) / scale)
            distance = np.nanmean(np.minimum(delta, 5), axis=(1, 2))
            nearest = np.argsort(np.where(np.isfinite(distance), distance, np.inf))[:5]
            center = np.nanmedian(bank[nearest], axis=0)
    return (sample - center) / scale


def metrics(labels, scores, alarms):
    labels = np.asarray(labels, bool)
    return dict(n=len(labels), good=int((~labels).sum()), bad=int(labels.sum()),
                auroc=float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
                good_cue_rate=float(np.mean(alarms[~labels])) if (~labels).any() else None,
                bad_cue_rate=float(np.mean(alarms[labels])) if labels.any() else None)


def experiment(rows, exercise, external=()):
    descriptors = [describe(r, exercise) for r in rows]
    x, geometry = map(np.stack, zip(*descriptors))
    views = np.array([r["view"] for r in rows])
    people = sorted({r["subject"] for r in rows})
    columns = COLUMNS[exercise]
    results = {m: [] for m in METHODS}
    audit = []
    pending = []
    transfer = {}
    for fold in range(5 if exercise == "squat" else 1):
        if exercise == "squat":
            roles = rehab26.fold_roles(people, fold)
            indices = [[i for i, r in enumerate(rows) if r["subject"] in role
                        and (k == 2 or not r["bad"])] for k, role in enumerate(roles)]
        else:
            indices = [[i for i, r in enumerate(rows) if r["split"] == role
                        and (role == "test" or not r["bad"])] for role in ["train", "validation", "test"]]
        train, cal, test = map(np.asarray, indices)
        sets = [{rows[i]["subject"] for i in ix} for ix in (train, cal, test)]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        assert all(not rows[i]["bad"] for i in np.r_[train, cal])
        router = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=5, class_weight="balanced",
                                      random_state=2609, n_jobs=1).fit(geometry[train], views[train])
        routed = router.predict(geometry)
        groups = {"all": fit_group(x[train], FLOORS[columns])}
        for v in VIEWS:
            ix = train[views[train] == v]
            if len(ix) >= 5:
                groups[v] = fit_group(x[ix], FLOORS[columns])
        record = dict(fold=fold+1, train_good=len(train), calibration_good=len(cal), test=len(test),
                      view_accuracy=float(np.mean(routed[test] == views[test])), thresholds={})
        for method in METHODS:
            def compute(i):
                key = routed[i] if method != "global_phase" and routed[i] in groups else "all"
                return cells(x[i], groups[key], method == "nearby_normal")
            # One threshold for the maximum over all observable phase/feature cells per repetition.
            maxima = np.array([np.nanmax(np.abs(compute(i))) for i in cal])
            threshold = float(np.quantile(maxima[np.isfinite(maxima)], .95, method="higher"))
            record["thresholds"][method] = threshold
            for i in test:
                signed = compute(i)
                if not np.isfinite(signed).any():
                    raise ValueError("No observable evaluation features")
                ph, col = np.unravel_index(np.nanargmax(np.abs(signed)), signed.shape)
                score = float(abs(signed[ph, col]) / max(threshold, 1e-6))
                pending.append((method, i, score, ANGLE_JOINTS[columns[col]]))
            if fold == 0 and external and method == "nearby_normal":
                for cohort in sorted({r["dataset"] for r in external}):
                    values = []
                    for row in external:
                        if row["dataset"] != cohort:
                            continue
                        desc, geo = describe(row, exercise)
                        view = router.predict(geo[None, :])[0]
                        signed = cells(desc, groups.get(view, groups["all"]), True)
                        values.append((row["bad"], float(np.nanmax(abs(signed)) / threshold)))
                    labels, score = map(np.asarray, zip(*values))
                    transfer[cohort] = metrics(labels, score, score > 1)
        audit.append(record)
    # No evaluation-label-dependent selection, thresholding or refit below this line.
    for method, i, score, joints in pending:
        r = rows[i]
        results[method].append((r, score, joints))
    output = {}
    for method, values in results.items():
        def report(subset):
            s = np.array([v[1] for v in subset])
            return metrics([v[0]["bad"] for v in subset], s, s > 1)
        output[method] = dict(overall=report(values),
                              by_person={str(p): report([t for t in values if t[0]["subject"] == p])
                                         for p in sorted({t[0]["subject"] for t in values})},
                              by_view={v: report([item for item in values if item[0]["view"] == v]) for v in VIEWS})
        if exercise == "squat":
            matches = [bool(set(js) & rehab26.REGIONS[r["intended_error"]]) for r, _, js in values
                       if r["bad"] and r["intended_error"] in rehab26.REGIONS]
            output[method]["top_feature_region_overlap"] = float(np.mean(matches))
    return dict(folds=audit, methods=output, external_fold_one=transfer)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for exercise in ["squat", "push_up"]:
        rows = rehab26.read_rows()[0] if exercise == "squat" else pushup_trial.load()
        external = []
        if exercise == "squat":
            from .train import collect
            from .model import prepare
            old_rows, _ = collect()
            external = [r for r in old_rows if r["profile"] == "squat" and r["split"] == "test"]
            for row in external:
                row["prepared"] = prepare(row["pose"])
            del old_rows
        result = experiment(rows, exercise, external)
        save_json(OUT / (exercise + ".json"), result)
        print(exercise, {m: v["overall"] for m, v in result["methods"].items()}, flush=True)


if __name__ == "__main__":
    main()
