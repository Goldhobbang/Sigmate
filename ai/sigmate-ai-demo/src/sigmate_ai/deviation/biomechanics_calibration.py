"""Calibrate the score with normal out-of-participant predictions."""
import argparse
import collections

import numpy as np

from . import biomechanics as geo, biomechanics_trial as trial
from sigmate_ai.coach.reference import save_json

ANCHOR_METHOD = {"squat": "two_rule_mean", "push_up": "by_view"}


def normalize(scores, cal, view, cal_views, participants, mode):
    """Same 95th percentile target, with two normal-only handling policies."""
    threshold = trial.percentile(cal, .95)
    if mode == "participant_max":
        threshold = max(trial.percentile(cal[participants == p], .95) for p in np.unique(participants))
    result = scores / threshold
    if mode == "view":
        for group in trial.VIEWS:
            subset = cal_views == group
            if np.sum(subset) >= 32 and len(set(participants[subset])) >= 2:
                q_view = trial.percentile(cal[subset], .95)
                weight = np.sum(subset) / (np.sum(subset)+40.)
                result[view == group] = scores[view == group] / (weight*q_view+(1.-weight)*threshold)
    return result


def collect_predictions(x, setup, views, exercise, tr, te, count, tail):
    predicted, inferred = trial.score_all({r: arr[te] for r, arr in x.items()}, setup[te],
                                          {r: arr[tr] for r, arr in x.items()}, setup[tr],
                                          views[tr], exercise, upper_tail=tail)
    raw = np.array([r[0] for r in predicted[ANCHOR_METHOD[exercise]]])
    ranks = [r[1] for r in predicted[ANCHOR_METHOD[exercise]]]
    return inferred[:count], raw[:count], inferred[count:], raw[count:], ranks[count:]


def majority_columns(votes):
    return np.array([collections.Counter(c).most_common(1)[0][0] for c in zip(*votes)])


def rank_vote(ranks):
    return [sorted(seq[0], key=lambda rule: sum(rank.index(rule) for rank in seq))
            for seq in zip(*ranks)]


def evaluation(rows, exercise, has_feet, external):
    combined = list(rows)
    cohorts = {}
    for dataset, cohort in external.items():
        cohorts[dataset] = (len(combined), len(combined)+len(cohort))
        combined.extend(cohort)
    x = trial.measure_matrix(combined, exercise, has_feet)
    setup = trial.read_setup(combined)
    views = np.array([r["view"] for r in combined])
    people = np.array([r["subject"] for r in combined])
    good = np.array([not r["bad"] for r in combined])
    primary = {key: [] for key in ("p90_tail", "crossfit_global", "crossfit_view", "crossfit_participant_max")}
    audit = []
    transfer = {}
    for fold, roles in enumerate(trial.splits(rows, exercise), 1):
        fit, cal, test = [np.array(sorted(ids)) for ids in roles]
        fit, cal = fit[good[fit]], cal[good[cal]]
        c_view, c_value, t_view, t_value, rankings = collect_predictions(
            x, setup, views, exercise, fit, np.r_[cal, test], len(cal), True)
        s = normalize(t_value, c_value, t_view, c_view, people[cal], "global")
        primary["p90_tail"].extend((rows[i], v, r) for i, v, r in zip(test, s, rankings))

        extra = np.arange(len(rows), len(combined)) if fold == 1 else np.empty(0, dtype=int)
        predict_ids = np.r_[test, extra]
        good_others = np.r_[fit, cal]
        cal_people = np.unique(people[good_others])
        rng = np.random.default_rng(2609)
        groups = np.array_split(rng.permutation(cal_people), 4)
        res_cal_view, res_cal_score, res_people = [], [], []
        res_test_view, res_test_score, res_test_rank = [], [], []
        members = []
        for group in groups:
            is_calibration = np.isin(people[good_others], group)
            a, b = good_others[~is_calibration], good_others[is_calibration]
            assert not (set(people[a]) & set(people[b]) or set(people[a]) & set(people[test])
                        or set(people[b]) & set(people[test]))
            assert good[a].all() and good[b].all()
            c_view, c_value, t_view, t_value, ranks = collect_predictions(
                x, setup, views, exercise, a, np.r_[b, predict_ids], len(b), False)
            res_cal_view.extend(c_view)
            res_cal_score.extend(c_value)
            res_people.extend(people[b])
            res_test_view.append(t_view)
            res_test_score.append(t_value)
            res_test_rank.append(ranks)
            members.append(dict(n_good_train=len(a), n_good_calibration=len(b)))
        assert len(res_cal_score) == len(good_others)
        median_score = np.median(res_test_score, axis=0)
        voted_view = majority_columns(res_test_view)
        rankings = rank_vote(res_test_rank)
        for name, mode in [("crossfit_global", "global"), ("crossfit_view", "view"),
                           ("crossfit_participant_max", "participant_max")]:
            s = normalize(median_score, np.asarray(res_cal_score), voted_view, np.asarray(res_cal_view),
                          np.asarray(res_people), mode)
            primary[name].extend((rows[i], v, r) for i, v, r in zip(test, s[:len(test)], rankings))
            if fold == 1 and name == "crossfit_view":
                for dataset, (left, right) in cohorts.items():
                    offset = len(test)-len(rows)
                    variants = [(combined[i], s[i+offset], rankings[i+offset]) for i in range(left, right)]
                    transfer[dataset] = trial.score_metrics(variants)
        audit.append(dict(fold=fold, test=len(test), normal_pool=len(res_cal_score), inner=members,
                          pooled_normal_q95=trial.percentile(res_cal_score, .95),
                          pooled_normal_q99=trial.percentile(res_cal_score, .99)))
        print("CROSS CALIBRATION", exercise, fold, flush=True)
    return dict(folds=audit, methods={m: trial.summarize(rows, exercise) for m, rows in primary.items()},
                external_fold_one_crossfit_view=transfer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True, choices=geo.RULES)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    exercise = args.exercise
    parts = exercise == "squat"
    rows = trial.prepare_rows(exercise, with_feet=parts)
    external = trial.load_transfer_squats(parts) if args.external and parts else {}
    report = evaluation(rows, exercise, parts, external)
    save_json(trial.OUT / (exercise+"-calibration.json"), report)
    print(exercise, {k: v["overall"] for k, v in report["methods"].items()}, flush=True)


if __name__ == "__main__":
    main()
